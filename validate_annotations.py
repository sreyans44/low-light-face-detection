from pathlib import Path
import cv2
from project_config import IMAGE_DIR, LABEL_DIR


def is_valid_box(box, width, height):
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height


def validate_annotations(image_dir=IMAGE_DIR, label_dir=LABEL_DIR):
    checked, errors = 0, []
    for label_path in sorted(Path(label_dir).glob("*.txt")):
        image_path = Path(image_dir) / f"{label_path.stem}.png"
        image = cv2.imread(str(image_path))
        if image is None:
            errors.append(f"Cannot read image: {image_path.name}")
            continue
        height, width = image.shape[:2]
        lines = label_path.read_text().strip().splitlines()
        try:
            if not lines:
                raise ValueError("empty annotation file")
            expected_count = int(lines[0])
            boxes = [list(map(int, line.split())) for line in lines[1:]]
            if len(boxes) != expected_count:
                errors.append(f"{label_path.name}: count mismatch")
                continue
            invalid = next((box for box in boxes if not is_valid_box(box, width, height)), None)
            if invalid is not None:
                errors.append(f"{label_path.name}: invalid coordinates {invalid}")
                continue
        except (ValueError, IndexError):
            errors.append(f"{label_path.name}: malformed annotation")
            continue
        checked += 1
    return checked, errors


def main():
    checked, errors = validate_annotations()
    print("Files checked:", checked)
    print("Errors:", len(errors))
    for error in errors[:20]:
        print(error)


if __name__ == "__main__":
    main()
