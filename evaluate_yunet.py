import argparse
import json

import numpy as np

from preprocessing import AVAILABLE_PIPELINES
from project_io import atomic_write_json, load_split_ids, validate_prediction_ids
from project_config import (
    LABEL_DIR,
    RESULTS_DIR,
    TUNING_IDS_FILE,
    EVALUATION_IDS_FILE,
    YUNET_CONFIDENCE_THRESHOLD,
    YUNET_NMS_THRESHOLD,
    YUNET_TOP_K,
)


IOU_THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate YuNet predictions for one preprocessing pipeline."
    )
    parser.add_argument(
        "--pipeline",
        choices=AVAILABLE_PIPELINES,
        default="Raw",
        help="Pipeline whose prediction file should be evaluated.",
    )
    parser.add_argument(
        "--split",
        choices=["tuning", "evaluation"],
        default="tuning",
        help="Dataset split to evaluate (default: tuning).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Must match the collector's image limit.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")
    return args


def prediction_file(pipeline_name, split="tuning"):
    return RESULTS_DIR / (
        f"yunet_{split}_predictions_{pipeline_name}_topk{YUNET_TOP_K}.json"
    )


def load_ground_truth(image_id):
    label_path = LABEL_DIR / f"{image_id}.txt"
    lines = label_path.read_text().strip().splitlines()

    expected_count = int(lines[0])
    boxes = [
        list(map(float, line.split()))
        for line in lines[1:]
    ]

    if len(boxes) != expected_count:
        raise ValueError(f"Count mismatch: {image_id}")

    return np.array(boxes, dtype=float).reshape(-1, 4)


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0, x2 - x1 + 1)
    intersection_height = max(0, y2 - y1 + 1)
    intersection = intersection_width * intersection_height

    area_a = (
        (box_a[2] - box_a[0] + 1)
        * (box_a[3] - box_a[1] + 1)
    )
    area_b = (
        (box_b[2] - box_b[0] + 1)
        * (box_b[3] - box_b[1] + 1)
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_ap(predictions, ground_truths):
    total_gt = sum(len(boxes) for boxes in ground_truths.values())

    if total_gt == 0:
        raise ValueError("No ground-truth faces found.")

    predictions.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    matched = {
        image_id: np.zeros(len(boxes), dtype=bool)
        for image_id, boxes in ground_truths.items()
    }

    true_positives = []
    false_positives = []

    for prediction in predictions:
        image_id = prediction["image_id"]
        pred_box = prediction["bbox"]
        gt_boxes = ground_truths[image_id]

        if len(gt_boxes) == 0:
            true_positives.append(0)
            false_positives.append(1)
            continue

        overlaps = np.array([
            calculate_iou(pred_box, gt_box)
            for gt_box in gt_boxes
        ])

        best_index = int(np.argmax(overlaps))
        best_iou = overlaps[best_index]

        if (
            best_iou >= IOU_THRESHOLD
            and not matched[image_id][best_index]
        ):
            true_positives.append(1)
            false_positives.append(0)
            matched[image_id][best_index] = True
        else:
            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    # All-points interpolated AP (same method as the original evaluator).
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum(
        (mrec[indices + 1] - mrec[indices])
        * mpre[indices + 1]
    )

    return ap, precision, recall, total_gt


def main():
    args = parse_args()

    expected_ids = load_split_ids(
        args.split, TUNING_IDS_FILE, EVALUATION_IDS_FILE, args.limit
    )
    predictions_path = prediction_file(args.pipeline, args.split)
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {predictions_path}\n"
            "Run the collector first with the same --split, --pipeline, and --limit."
        )

    with predictions_path.open(encoding="utf-8") as handle:
        saved_predictions = json.load(handle)

    validate_prediction_ids(saved_predictions, expected_ids, args.split)

    ground_truths = {}
    predictions = []

    for image_id, image_predictions in saved_predictions.items():
        ground_truths[image_id] = load_ground_truth(image_id)

        for prediction in image_predictions:
            predictions.append({
                "image_id": image_id,
                "bbox": prediction["bbox"],
                "confidence": prediction["confidence"],
            })

    ap, precision, recall, total_gt = calculate_ap(
        predictions,
        ground_truths,
    )

    print("\n========== YuNet Evaluation ==========")
    print("Pipeline:", args.pipeline)
    print("Images evaluated:", len(ground_truths))
    print("Ground-truth faces:", total_gt)
    print("Predictions:", len(predictions))
    print("IoU threshold:", IOU_THRESHOLD)
    print(f"AP@0.5: {ap:.6f}")
    print(f"AP@0.5 (%): {ap * 100:.2f}%")
    print("\nPrecision and recall at selected ranks:")

    for rank in [100, 500, 1000, 5000, 10000, 25000]:
        if rank <= len(precision):
            print(
                f"Top {rank:6d} predictions | "
                f"Precision: {precision[rank - 1]:.4f} | "
                f"Recall: {recall[rank - 1]:.4f}"
            )

    print("======================================")

    output = {
        "detector": "YuNet",
        "pipeline": args.pipeline,
        "split": args.split,
        "images": len(ground_truths),
        "ground_truth_faces": total_gt,
        "predictions": len(predictions),
        "iou_threshold": IOU_THRESHOLD,
        "ap50": float(ap),
        "detector_parameters": {
            "confidence_threshold": YUNET_CONFIDENCE_THRESHOLD,
            "nms_threshold": YUNET_NMS_THRESHOLD,
            "top_k": YUNET_TOP_K,
        },
        "prediction_file": predictions_path.name,
    }

    output_path = RESULTS_DIR / (
        f"yunet_{args.split}_metrics_{args.pipeline}_topk{YUNET_TOP_K}.json"
    )
    atomic_write_json(output_path, output)
    print("Metrics saved:", output_path)


if __name__ == "__main__":
    main()
