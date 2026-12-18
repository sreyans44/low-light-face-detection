
from pathlib import Path
import argparse
import json
import time
import sys

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from project_config import (
    IMAGE_DIR,
    RETINAFACE_CONFIDENCE_THRESHOLD,
    RETINAFACE_TOP_K,
    RETINAFACE_NMS_THRESHOLD,
    RETINAFACE_KEEP_TOP_K,
    TUNING_IDS_FILE,
    EVALUATION_IDS_FILE,
    RESULTS_DIR,
)
from project_io import atomic_write_json, load_split_ids, validate_prediction_ids
from preprocessing import preprocess, AVAILABLE_PIPELINES

from data import cfg_re50
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
from models.retinaface import RetinaFace
from utils.box_utils import decode


CHECKPOINT = SCRIPT_DIR / "weights" / "retinaface-resnet-50.pth"

CONFIDENCE_THRESHOLD = RETINAFACE_CONFIDENCE_THRESHOLD
TOP_K = RETINAFACE_TOP_K
NMS_THRESHOLD = RETINAFACE_NMS_THRESHOLD
KEEP_TOP_K = RETINAFACE_KEEP_TOP_K


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline",
        choices=AVAILABLE_PIPELINES,
        default="Raw",
        help="Preprocessing pipeline to use",
    )
    parser.add_argument(
        "--split", choices=["tuning", "evaluation"], default="tuning",
        help="Dataset split to process (default: tuning)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Number of initial split images to process; default is all",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")

    return args


def load_model(model, checkpoint_path):
    print("Loading checkpoint:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    checkpoint = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in checkpoint.items()
    }

    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(checkpoint.keys())

    print("Missing keys:", len(model_keys - checkpoint_keys))
    print("Unused keys:", len(checkpoint_keys - model_keys))
    print("Used keys:", len(model_keys & checkpoint_keys))

    assert len(model_keys & checkpoint_keys) > 0

    model.load_state_dict(checkpoint, strict=False)
    return model


def predict(net, image):
    height, width = image.shape[:2]

    # Original RetinaFace input preprocessing.
    img = np.float32(image.copy())
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)

    img_tensor = torch.from_numpy(img).unsqueeze(0)

    scale = torch.tensor(
        [width, height, width, height],
        dtype=torch.float32,
    )

    with torch.no_grad():
        loc, conf, _ = net(img_tensor)

    priorbox = PriorBox(
        cfg_re50,
        image_size=(height, width),
    )
    priors = priorbox.forward()

    boxes = decode(
        loc.squeeze(0),
        priors,
        cfg_re50["variance"],
    )

    boxes = boxes * scale
    boxes = boxes.cpu().numpy()
    scores = conf.squeeze(0).cpu().numpy()[:, 1]

    inds = np.where(scores > CONFIDENCE_THRESHOLD)[0]
    boxes = boxes[inds]
    scores = scores[inds]

    candidate_count = len(scores)

    order = scores.argsort()[::-1][:TOP_K]
    boxes = boxes[order]
    scores = scores[order]

    if len(boxes) == 0:
        return [], candidate_count, 0, False

    detections = np.hstack(
        (boxes, scores[:, np.newaxis])
    ).astype(np.float32, copy=False)

    keep = py_cpu_nms(detections, NMS_THRESHOLD)
    detections = detections[keep]

    post_nms_count = len(detections)
    was_truncated = post_nms_count > KEEP_TOP_K

    detections = detections[:KEEP_TOP_K]

    predictions = []

    for detection in detections:
        predictions.append({
            "bbox": [
                float(detection[0]),
                float(detection[1]),
                float(detection[2]),
                float(detection[3]),
            ],
            "confidence": float(detection[4]),
        })

    return predictions, candidate_count, post_nms_count, was_truncated


def main():
    args = parse_args()

    torch.set_grad_enabled(False)
    cudnn.benchmark = False
    device = torch.device("cpu")

    print("Pipeline:", args.pipeline)
    print("Device:", device)

    net = RetinaFace(cfg=cfg_re50, phase="test")
    net = load_model(net, CHECKPOINT)
    net.eval()
    net = net.to(device)

    print("RetinaFace loaded successfully.")

    image_ids = load_split_ids(
        args.split, TUNING_IDS_FILE, EVALUATION_IDS_FILE, args.limit
    )

    all_predictions = {}
    candidate_counts = []
    post_nms_counts = []
    truncated_images = 0
    per_image_runtime_seconds = {}

    start_time = time.time()

    for index, image_id in enumerate(image_ids, start=1):
        image_path = IMAGE_DIR / f"{image_id}.png"

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise FileNotFoundError(image_path)

        # Runtime covers preprocessing and detector inference for each image.
        image_start = time.perf_counter()
        processed_image = preprocess(image, args.pipeline)

        predictions, candidate_count, post_nms_count, was_truncated = predict(
            net,
            processed_image,
        )
        per_image_runtime_seconds[str(image_id)] = time.perf_counter() - image_start

        post_nms_counts.append(post_nms_count)

        if was_truncated:
            truncated_images += 1

        all_predictions[str(image_id)] = predictions
        candidate_counts.append(candidate_count)

        if index % 10 == 0 or index == len(image_ids):
            total = sum(len(p) for p in all_predictions.values())
            print(
                f"Processed {index}/{len(image_ids)} images | "
                f"Predictions: {total}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    split_prefix = f"retinaface_{args.split}_predictions"
    output_file = RESULTS_DIR / f"{split_prefix}_{args.pipeline}_topk{TOP_K}.json"
    metadata_file = RESULTS_DIR / f"{split_prefix}_{args.pipeline}_topk{TOP_K}_metadata.json"

    validate_prediction_ids(all_predictions, image_ids, args.split)
    atomic_write_json(output_file, all_predictions)

    metadata = {
        "detector": "RetinaFace ResNet50",
        "pipeline": args.pipeline,
        "split": args.split,
        "images": len(image_ids),
        "image_ids": image_ids,
        "runtime_scope": "preprocessing_and_detector_inference",
        "per_image_runtime_seconds": per_image_runtime_seconds,
        "runtime_seconds_total": float(sum(per_image_runtime_seconds.values())),
        "runtime_seconds_mean": float(np.mean(list(per_image_runtime_seconds.values()))),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "top_k": TOP_K,
        "nms_threshold": NMS_THRESHOLD,
        "keep_top_k": KEEP_TOP_K,
        "device": str(device),
        "candidate_count_max": max(candidate_counts),
        "candidate_count_mean": float(np.mean(candidate_counts)),
    }

    atomic_write_json(metadata_file, metadata)

    total_predictions = sum(
        len(p) for p in all_predictions.values()
    )

    print("\n========== Pre-NMS Candidate Analysis ==========")
    print("Maximum candidates in one image:", max(candidate_counts))
    print("Average candidates per image:", round(np.mean(candidate_counts), 2))
    print("Images exceeding TOP_K:", sum(c > TOP_K for c in candidate_counts))
    print("Images reaching TOP_K:", sum(c >= TOP_K for c in candidate_counts))

    print("\n========== Post-NMS Analysis ==========")
    print("Maximum detections after NMS:", max(post_nms_counts))
    print("Average detections after NMS:", round(np.mean(post_nms_counts), 2))
    print("Images reaching KEEP_TOP_K:", sum(c >= KEEP_TOP_K for c in post_nms_counts))
    print("Images actually truncated:", truncated_images)

    print("\n========== Collection Complete ==========")
    print("Pipeline:", args.pipeline)
    print("Images:", len(all_predictions))
    print("Total predictions:", total_predictions)
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
    print("Saved:", output_file)
    print("Metadata saved:", metadata_file)


if __name__ == "__main__":
    main()
