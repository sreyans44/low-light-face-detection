from pathlib import Path
import json
import numpy as np
from project_config import LABEL_DIR, RESULTS_DIR, TUNING_IDS_FILE, YUNET_TOP_K

PREDICTION_FILE = RESULTS_DIR / f"yunet_tuning_predictions_topk{YUNET_TOP_K}.json"
IOU_THRESHOLD = 0.5
BINS = {
    "Tiny (area < 256)": (0, 256),
    "Small (256–1023)": (256, 1024),
    "Medium (1024–4095)": (1024, 4096),
    "Large (area >= 4096)": (4096, float("inf"))
}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


def matched_ground_truth_indices(gt_boxes, predictions, iou_threshold=IOU_THRESHOLD):
    """Return a maximum-cardinality one-to-one match at the IoU threshold."""
    candidates = []
    for gt in gt_boxes:
        overlaps = [
            (index, iou(prediction["bbox"], gt))
            for index, prediction in enumerate(predictions)
        ]
        qualifying = [
            (index, overlap)
            for index, overlap in overlaps
            if overlap >= iou_threshold
        ]
        candidates.append(sorted(qualifying, key=lambda item: item[1], reverse=True))

    # Match the most constrained faces first, reassigning an earlier proposal
    # when that allows both faces to be covered.
    order = sorted(range(len(gt_boxes)), key=lambda index: len(candidates[index]))
    prediction_to_ground_truth = {}

    def assign(gt_index, visited_predictions):
        for prediction_index, _ in candidates[gt_index]:
            if prediction_index in visited_predictions:
                continue
            visited_predictions.add(prediction_index)
            previous_gt = prediction_to_ground_truth.get(prediction_index)
            if previous_gt is None or assign(previous_gt, visited_predictions):
                prediction_to_ground_truth[prediction_index] = gt_index
                return True
        return False

    for gt_index in order:
        assign(gt_index, set())
    return set(prediction_to_ground_truth.values())


def validate_prediction_ids(saved_predictions, expected_ids):
    expected = {str(image_id) for image_id in expected_ids}
    missing, extra = expected - set(saved_predictions), set(saved_predictions) - expected
    if missing or extra:
        raise ValueError(
            f"Prediction image IDs do not match tuning split: "
            f"{len(missing)} missing, {len(extra)} unexpected."
        )


def main():
    with open(PREDICTION_FILE) as f:
        predictions = json.load(f)
    with open(TUNING_IDS_FILE) as f:
        expected_ids = json.load(f)
    validate_prediction_ids(predictions, expected_ids)

    stats = {name: {"total": 0, "detected": 0} for name in BINS}
    for image_id, image_predictions in predictions.items():
        label_path = LABEL_DIR / f"{image_id}.txt"
        lines = label_path.read_text().strip().splitlines()
        expected_count = int(lines[0])
        gt_boxes = [list(map(float, line.split())) for line in lines[1:]]
        if len(gt_boxes) != expected_count:
            raise ValueError(f"Annotation count mismatch: {label_path}")
        matched = matched_ground_truth_indices(gt_boxes, image_predictions)
        for index, gt in enumerate(gt_boxes):
            area = (gt[2] - gt[0] + 1) * (gt[3] - gt[1] + 1)
            for name, (lower, upper) in BINS.items():
                if lower <= area < upper:
                    stats[name]["total"] += 1
                    stats[name]["detected"] += int(index in matched)
                    break

    print("\n===== Proposal Recall by Face Size =====")
    for name, values in stats.items():
        total, detected = values["total"], values["detected"]
        recall = detected / total if total else 0
        print(f"{name:25s} | Faces: {total:4d} | Matched: {detected:4d} | Recall: {recall * 100:.2f}%")


if __name__ == "__main__":
    main()
