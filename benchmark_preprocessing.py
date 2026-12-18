from pathlib import Path
import csv
import json
import random
import time

import cv2
import numpy as np
from project_config import IMAGE_DIR, TUNING_IDS_FILE


# Keep these settings fixed when comparing pipelines.
SAMPLE_SIZE = 20
REPEATS = 5
WARMUP_RUNS = 2
RANDOM_SEED = 42


with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)

if not tuning_ids:
    raise ValueError("The tuning split is empty.")

sample_ids = tuning_ids[:SAMPLE_SIZE]


def gamma_correction(image, gamma=1.5):
    lut = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(image, lut)


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_nlm(image):
    return cv2.fastNlMeansDenoisingColored(
        image, None, 10, 10, 7, 21
    )


# The eight pipelines and their processing parameters are unchanged.
pipelines = {
    "Raw": lambda img: img.copy(),
    "Gamma": lambda img: gamma_correction(img),
    "CLAHE": lambda img: apply_clahe(img),
    "NLM": lambda img: apply_nlm(img),
    "Gamma_NLM": lambda img: apply_nlm(gamma_correction(img)),
    "NLM_Gamma": lambda img: gamma_correction(apply_nlm(img)),
    "CLAHE_NLM": lambda img: apply_nlm(apply_clahe(img)),
    "NLM_CLAHE": lambda img: apply_clahe(apply_nlm(img)),
}


# Read images before timing so disk I/O is excluded.
images = {}
for image_id in sample_ids:
    image_path = IMAGE_DIR / f"{image_id}.png"
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    images[image_id] = image


# Warm up every pipeline before collecting measurements.
warmup_image = images[sample_ids[0]]
for name, operation in pipelines.items():
    for _ in range(WARMUP_RUNS):
        processed = operation(warmup_image)
        if processed is None or processed.shape != warmup_image.shape:
            raise ValueError(f"Invalid warm-up output from {name}")


rng = random.Random(RANDOM_SEED)
measurements = {name: [] for name in pipelines}

# Randomize both image and pipeline order on every repeat. This interleaves
# measurements instead of timing all runs of one pipeline consecutively.
for _ in range(REPEATS):
    image_order = sample_ids.copy()
    rng.shuffle(image_order)

    for image_id in image_order:
        image = images[image_id]
        pipeline_order = list(pipelines)
        rng.shuffle(pipeline_order)

        for name in pipeline_order:
            start = time.perf_counter()
            processed = pipelines[name](image)
            elapsed = time.perf_counter() - start

            if processed is None or processed.shape != image.shape:
                raise ValueError(
                    f"Invalid output from {name}, image {image_id}"
                )

            measurements[name].append(elapsed * 1000)


results = []
print("\\n===== Preprocessing Latency Benchmark =====")
print(
    f"Images: {len(sample_ids)} | Repeats/image: {REPEATS} | "
    f"Warm-ups/pipeline: {WARMUP_RUNS} | Seed: {RANDOM_SEED}"
)

for name, times_ms in measurements.items():
    values = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(values))
    mean_ms = float(np.mean(values))
    p25_ms, p75_ms = np.percentile(values, [25, 75])
    iqr_ms = float(p75_ms - p25_ms)

    results.append({
        "pipeline": name,
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "p25_ms": float(p25_ms),
        "p75_ms": float(p75_ms),
        "iqr_ms": iqr_ms,
        "runs": int(values.size),
        "total_seconds": float(np.sum(values) / 1000.0),
    })

    print(
        f"{name:12s} | Median: {median_ms:.2f} ms | "
        f"IQR: {iqr_ms:.2f} ms | Mean: {mean_ms:.2f} ms"
    )


output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "preprocessing_benchmark.csv"

fieldnames = [
    "pipeline", "median_ms", "mean_ms", "p25_ms", "p75_ms",
    "iqr_ms", "runs", "total_seconds"
]

with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print("\\nBenchmark completed.")
print(f"Results saved to {output_path}")
print("Images benchmarked:", len(sample_ids))
print("Timed runs per pipeline:", len(sample_ids) * REPEATS)
