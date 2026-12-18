from pathlib import Path
import cv2
from project_config import IMAGE_DIR, LABEL_DIR




def load_sample(image_id):
    image_path = IMAGE_DIR / f"{image_id}.png"
    label_path = LABEL_DIR / f"{image_id}.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    lines = label_path.read_text().strip().splitlines()

    number_of_faces = int(lines[0])

    boxes = [
        list(map(int, line.split()))
        for line in lines[1:]
    ]

    if len(boxes) != number_of_faces:
        raise ValueError(f"Annotation count mismatch: {image_id}")

    return image, boxes


if __name__ == "__main__":
    for image_id in ["1", "10", "1595", "3875", "5344", "5988"]:
        image, boxes = load_sample(image_id)

        print(
            f"{image_id}.png | "
            f"Image: {image.shape[1]}x{image.shape[0]} | "
            f"Faces: {len(boxes)}"
        )   