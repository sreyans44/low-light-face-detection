
from pathlib import Path
import json
import cv2
import statistics
from project_config import IMAGE_DIR, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL


MODEL_PATH = YUNET_MODEL

with open("data/tuning_ids.json") as f:
    tuning_ids = json.load(f)

thresholds = [0.001, 0.01, 0.1, 0.3, 0.5, 0.7]

for threshold in thresholds:

    detector = cv2.FaceDetectorYN_create(
        str(MODEL_PATH),
        "",
        (320, 320),
        threshold,
        YUNET_NMS_THRESHOLD,
        YUNET_TOP_K,
    cv2.dnn.DNN_BACKEND_OPENCV,
    cv2.dnn.DNN_TARGET_CPU
    )

    counts = []

    for image_id in tuning_ids:
        image = cv2.imread(
            str(IMAGE_DIR / f"{image_id}.png")
        )

        detector.setInputSize(
            (image.shape[1], image.shape[0])
        )

        _, faces = detector.detect(image)

        counts.append(
            0 if faces is None else len(faces)
        )

    print(
        f"Threshold: {threshold:.3f} | "
        f"Total detections: {sum(counts)} | "
        f"Mean per image: {statistics.mean(counts):.2f} | "
        f"Images with zero detections: "
        f"{sum(c == 0 for c in counts)}"
    )
