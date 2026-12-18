
import cv2
import time

from preprocessing import preprocess, AVAILABLE_PIPELINES

from project_config import IMAGE_DIR

IMAGE_PATH = str(IMAGE_DIR / "1.png")
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

print("Input shape:", image.shape)
print("\nTesting pipelines:\n")

for name in AVAILABLE_PIPELINES:
    start = time.perf_counter()

    output = preprocess(image, name)

    elapsed = (time.perf_counter() - start) * 1000

    assert output.shape == image.shape
    assert output.dtype == image.dtype
    assert output is not None

    print(f"{name:20s} | {elapsed:8.2f} ms | PASS")

print("\nAll pipelines passed.")
