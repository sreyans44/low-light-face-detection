
from pathlib import Path
import json
import time
import statistics
import cv2
from project_config import (YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL, IMAGE_DIR, TUNING_IDS_FILE)


MODEL_PATH = (
    YUNET_MODEL
)

with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)

sample_ids = tuning_ids[:20]

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

detector = cv2.FaceDetectorYN_create(
    str(MODEL_PATH),
    "",
    (320, 320),
    YUNET_CONFIDENCE_THRESHOLD,
    YUNET_NMS_THRESHOLD,
    YUNET_TOP_K,
    cv2.dnn.DNN_BACKEND_OPENCV,
    cv2.dnn.DNN_TARGET_CPU
)

# Warm-up
first_image = cv2.imread(
    str(IMAGE_DIR / f"{sample_ids[0]}.png")
)

if first_image is None:
    raise FileNotFoundError(IMAGE_DIR / f"{sample_ids[0]}.png")

detector.setInputSize(
    (first_image.shape[1], first_image.shape[0])
)

for _ in range(10):
    detector.detect(first_image)

times = []
face_counts = []

# Five inference runs per image
for image_id in sample_ids:
    image = cv2.imread(
        str(IMAGE_DIR / f"{image_id}.png")
    )

    if image is None:
        raise FileNotFoundError(f"Image {image_id} not found")

    detector.setInputSize((image.shape[1], image.shape[0]))

    for _ in range(5):
        start = time.perf_counter()
        _, faces = detector.detect(image)
        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

    face_counts.append(0 if faces is None else len(faces))

print("Images:", len(sample_ids))
print("Total timed runs:", len(times))
print(f"Median inference: {statistics.median(times):.2f} ms")
print(f"Mean inference: {statistics.mean(times):.2f} ms")
print(f"IQR: {statistics.quantiles(times, n=4)[2] - statistics.quantiles(times, n=4)[0]:.2f} ms")
print("Detected faces in last run per image:", sum(face_counts))
print(f"Estimated time for 1,000 images: {statistics.median(times):.2f} seconds")
