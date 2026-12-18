from pathlib import Path
from project_config import IMAGE_DIR, LABEL_DIR

image_dir = IMAGE_DIR
label_dir = LABEL_DIR

images = {p.stem for p in image_dir.glob("*.png")}
labels = {p.stem for p in label_dir.glob("*.txt")}

print("Images:", len(images))
print("Labels:", len(labels))
print("Images without labels:", len(images - labels))
print("Labels without images:", len(labels - images))

print("Examples without labels:", sorted(images - labels)[:10])
print("Examples without images:", sorted(labels - images)[:10])