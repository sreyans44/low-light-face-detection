
from pathlib import Path
import json
import cv2

# Dataset paths
IMAGE_DIR = Path.home() / "Downloads/DarkFace_Train_2021/image"
LABEL_DIR = Path.home() / "Downloads/DarkFace_Train_2021/label"

# Project paths
PROJECT_DIR = Path.home() / "lowlight"

PREDICTION_FILE = (
    PROJECT_DIR / "results/retinaface_tuning_predictions.json"
)

TUNING_IDS_FILE = PROJECT_DIR / "data/tuning_ids.json"

OUTPUT_DIR = (
    PROJECT_DIR / "results/retinaface_visual_check"
)

# Visualization settings
VIS_THRESHOLD = 0.6
NUMBER_OF_IMAGES = 8

# Load tuning IDs
with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)

# Load saved RetinaFace predictions
with open(PREDICTION_FILE) as f:
    all_predictions = json.load(f)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


for image_id in tuning_ids[:NUMBER_OF_IMAGES]:

    # Load original image
    image_path = IMAGE_DIR / f"{image_id}.png"
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    # Load ground-truth annotations
    label_path = LABEL_DIR / f"{image_id}.txt"
    lines = label_path.read_text().strip().splitlines()

    ground_truth_count = int(lines[0])

    # Draw ground truth in green
    for line in lines[1:]:

        x1, y1, x2, y2 = map(int, line.split())

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Get RetinaFace predictions
    predictions = all_predictions[str(image_id)]

    drawn_count = 0

    # Draw only predictions above confidence threshold
    for prediction in predictions:

        confidence = prediction["confidence"]

        if confidence < VIS_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(
            int,
            prediction["bbox"]
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            image,
            f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1
        )

        drawn_count += 1

    # Save visualization
    output_path = OUTPUT_DIR / f"{image_id}.jpg"

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise RuntimeError(f"Could not save image: {output_path}")

    print(
        f"Image {image_id}: "
        f"Ground truth = {ground_truth_count}, "
        f"Total predictions = {len(predictions)}, "
        f"Drawn (confidence >= {VIS_THRESHOLD}) = {drawn_count}"
    )


print("\nVisualizations saved to:", OUTPUT_DIR)
