import argparse
import json
import time
from pathlib import Path

import cv2

from preprocessing import preprocess, AVAILABLE_PIPELINES
from project_config import (
    YUNET_CONFIDENCE_THRESHOLD,
    YUNET_NMS_THRESHOLD,
    YUNET_TOP_K,
    YUNET_MODEL,
    IMAGE_DIR,
    TUNING_IDS_FILE,
    EVALUATION_IDS_FILE,
    RESULTS_DIR,
)
from project_io import atomic_write_json, load_split_ids, validate_prediction_ids


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect YuNet predictions for one preprocessing pipeline."
    )
    parser.add_argument(
        "--pipeline",
        choices=AVAILABLE_PIPELINES,
        default="Raw",
        help="Preprocessing pipeline to apply (default: Raw).",
    )
    parser.add_argument(
        "--split", choices=["tuning", "evaluation"], default="tuning",
        help="Dataset split to process (default: tuning).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional number of initial split images to process, e.g. 20.",
    )
    return parser.parse_args()


def prediction_output_path(pipeline_name, split="tuning"):
    return RESULTS_DIR / (
        f"yunet_{split}_predictions_{pipeline_name}_topk{YUNET_TOP_K}.json"
    )


def main():
    args = parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")
    image_ids = load_split_ids(
        args.split, TUNING_IDS_FILE, EVALUATION_IDS_FILE, args.limit
    )

    detector = cv2.FaceDetectorYN_create(
        str(YUNET_MODEL),
        "",
        (320, 320),
        YUNET_CONFIDENCE_THRESHOLD,
        YUNET_NMS_THRESHOLD,
        YUNET_TOP_K,
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )

    all_predictions = {}
    per_image_runtime_seconds = {}

    for index, image_id in enumerate(image_ids, start=1):
        image_path = IMAGE_DIR / f"{image_id}.png"
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        # Runtime covers preprocessing and detector inference for each image.
        image_start = time.perf_counter()
        detector_image = preprocess(image, args.pipeline)

        height, width = detector_image.shape[:2]
        detector.setInputSize((width, height))

        _, faces = detector.detect(detector_image)
        per_image_runtime_seconds[str(image_id)] = time.perf_counter() - image_start

        predictions = []

        if faces is not None:
            for face in faces:
                x, y, w, h = face[:4]
                confidence = float(face[14])

                # Preserve the existing inclusive xyxy conversion.
                x1 = float(x)
                y1 = float(y)
                x2 = float(x + w - 1)
                y2 = float(y + h - 1)

                predictions.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                })

        all_predictions[str(image_id)] = predictions

        if index % 10 == 0 or index == len(image_ids):
            print(
                f"Pipeline {args.pipeline}: "
                f"processed {index}/{len(image_ids)} images"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    validate_prediction_ids(all_predictions, image_ids, args.split)
    output_path = prediction_output_path(args.pipeline, args.split)
    atomic_write_json(output_path, all_predictions)

    metadata = {
        "detector": "YuNet",
        "pipeline": args.pipeline,
        "split": args.split,
        "images": len(all_predictions),
        "image_ids": image_ids,
        "runtime_scope": "preprocessing_and_detector_inference",
        "per_image_runtime_seconds": per_image_runtime_seconds,
        "runtime_seconds_total": float(sum(per_image_runtime_seconds.values())),
        "runtime_seconds_mean": float(sum(per_image_runtime_seconds.values()) / len(per_image_runtime_seconds)),
        "preprocessing": {
            "gamma": 1.5,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": [8, 8],
            "nlm": {
                "h": 10,
                "h_color": 10,
                "template_window_size": 7,
                "search_window_size": 21,
            },
        },
        "detector_parameters": {
            "confidence_threshold": YUNET_CONFIDENCE_THRESHOLD,
            "nms_threshold": YUNET_NMS_THRESHOLD,
            "top_k": YUNET_TOP_K,
            "input_size": "original image dimensions",
            "backend": "OpenCV",
            "target": "CPU",
            "model": str(YUNET_MODEL),
        },
        "opencv_version": cv2.__version__,
        "prediction_file": output_path.name,
    }

    metadata_path = output_path.with_name(
        output_path.stem + "_metadata.json"
    )
    atomic_write_json(metadata_path, metadata)

    total_predictions = sum(len(items) for items in all_predictions.values())

    print("\nYuNet prediction collection completed.")
    print("Pipeline:", args.pipeline)
    print("Images:", len(all_predictions))
    print("Total predictions:", total_predictions)
    print("Predictions saved:", output_path)
    print("Metadata saved:", metadata_path)


if __name__ == "__main__":
    main()
