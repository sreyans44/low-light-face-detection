
import cv2
import json
from project_config import (YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL, IMAGE_DIR, TUNING_IDS_FILE, RESULTS_DIR)

# Use a fixed tuning image to keep diagnostics off the reserved split.
with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)
image_path = IMAGE_DIR / f"{tuning_ids[0]}.png"

# Load the selected tuning image.
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError(f"Could not read image: {image_path}")

height, width = image.shape[:2]

print("Selected image:", image_path.name)
print("Image dimensions:", width, "x", height)

# 4. Load YuNet
detector = cv2.FaceDetectorYN_create(
    str(YUNET_MODEL),
    "",
    (width, height),
    YUNET_CONFIDENCE_THRESHOLD,
    YUNET_NMS_THRESHOLD,
    YUNET_TOP_K,
    cv2.dnn.DNN_BACKEND_OPENCV,
    cv2.dnn.DNN_TARGET_CPU
)

# 5. Detect faces
_, faces = detector.detect(image)

# 6. Draw bounding boxes
if faces is not None:
    for face in faces:
        x, y, w, h = face[:4].astype(int)
        confidence = face[14]

        cv2.rectangle(
            image,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"{confidence:.2f}",
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    print("Faces detected:", len(faces))
else:
    print("No faces detected.")

# 7. Save output
output_dir = RESULTS_DIR
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "yunet_first_detection.jpg"
cv2.imwrite(str(output_path), image)

print("Saved output:", output_path.resolve())

# 8. Display image
display_image = image.copy()

scale = min(1200 / width, 900 / height, 1.0)

if scale < 1:
    display_image = cv2.resize(
        display_image,
        None,
        fx=scale,
        fy=scale
    )

cv2.imshow("YuNet - DARK FACE Detection", display_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
