
from pathlib import Path
import json
import numpy as np
from project_config import LABEL_DIR


with open("data/tuning_ids.json") as f:
    image_ids = json.load(f)

face_areas = []
face_widths = []
face_heights = []

for image_id in image_ids:
    label_path = LABEL_DIR / f"{image_id}.txt"
    lines = label_path.read_text().strip().splitlines()

    for line in lines[1:]:
        x1, y1, x2, y2 = map(float, line.split())

        width = x2 - x1 + 1
        height = y2 - y1 + 1

        face_widths.append(width)
        face_heights.append(height)
        face_areas.append(width * height)

areas = np.array(face_areas)
widths = np.array(face_widths)
heights = np.array(face_heights)

print("Total faces:", len(areas))
print("Median face width:", np.median(widths))
print("Median face height:", np.median(heights))
print("Median face area:", np.median(areas))

print("\nFace size distribution:")

bins = [
    ("Tiny (area < 256)", 0, 256),
    ("Small (256–1023)", 256, 1024),
    ("Medium (1024–4095)", 1024, 4096),
    ("Large (area >= 4096)", 4096, float("inf"))
]

for name, lower, upper in bins:
    count = np.sum((areas >= lower) & (areas < upper))
    print(
        f"{name}: {count} "
        f"({count / len(areas) * 100:.2f}%)"
    )
