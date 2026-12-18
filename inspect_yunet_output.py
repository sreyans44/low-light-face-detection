
from pathlib import Path
import cv2
from project_config import (YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL, IMAGE_DIR)
import json


MODEL_PATH = YUNET_MODEL

with open("data/tuning_ids.json") as f:
    tuning_ids = json.load(f)

image_id = tuning_ids[0]

image = cv2.imread(
    str(IMAGE_DIR / f"{image_id}.png")
)

detector = cv2.FaceDetectorYN_create(
    str(YUNET_MODEL),
    "",
    (320, 320),
    YUNET_CONFIDENCE_THRESHOLD,
    YUNET_NMS_THRESHOLD,
    YUNET_TOP_K,
    cv2.dnn.DNN_BACKEND_OPENCV,
    cv2.dnn.DNN_TARGET_CPU
)

detector.setInputSize(
    (image.shape[1], image.shape[0])
)

_, faces = detector.detect(image)

print("Image ID:", image_id)

if faces is None:
    print("No detections")
else:
    print("Output shape:", faces.shape)
    print("First five predictions:")
    print(faces[:5])
    print("Number of predictions:", len(faces))
