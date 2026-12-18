
from pathlib import Path
import json
import cv2
from project_config import (YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL, IMAGE_DIR, LABEL_DIR, TUNING_IDS_FILE, RESULTS_DIR)

MODEL_PATH = YUNET_MODEL

with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)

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

output_dir = RESULTS_DIR / "yunet_visual_check"
output_dir.mkdir(parents=True, exist_ok=True)

for image_id in tuning_ids[:8]:
    image = cv2.imread(str(IMAGE_DIR / f"{image_id}.png"))

    if image is None:
        raise FileNotFoundError(image_id)

    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    # Draw ground truth in green
    label_path = LABEL_DIR / f"{image_id}.txt"
    lines = label_path.read_text().strip().splitlines()

    for line in lines[1:]:
        x1, y1, x2, y2 = map(int, line.split())
        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

    # Draw YuNet predictions in red
    if faces is not None:
        for face in faces:
            x, y, w, h = face[:4].astype(int)

            cv2.rectangle(
                image, (x, y), (x + w - 1, y + h - 1),
                (0, 0, 255), 2
            )

    output_path = output_dir / f"{image_id}.jpg"
    cv2.imwrite(str(output_path), image)

    print(
        f"Image {image_id}: "
        f"Ground truth = {len(lines) - 1}, "
        f"YuNet predictions = {0 if faces is None else len(faces)}"
    )

print("Saved visualizations:", output_dir)
