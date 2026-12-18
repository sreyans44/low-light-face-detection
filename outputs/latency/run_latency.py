"""Measure preprocessing and CPU detector latency using project inference code."""
from pathlib import Path
import json
import platform
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from project_config import (  # noqa: E402
    EVALUATION_IDS_FILE, IMAGE_DIR, YUNET_MODEL,
    YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K,
)
from preprocessing import AVAILABLE_PIPELINES, preprocess  # noqa: E402

# Import the collector's exact RetinaFace prediction and model-loading functions.
RETINAFACE_DIR = PROJECT / "retinaface"
sys.path.insert(0, str(RETINAFACE_DIR))
import collect_retinaface_predictions as retina_collector  # noqa: E402

OUT = Path(__file__).resolve().parent
N_VALIDATION_IDS = 500
N_PREPROCESS_IMAGES = 20
N_DETECTOR_IMAGES = 50
PREPROCESS_REPEATS_PER_IMAGE = 50
WARMUPS = 10
DETECTOR_REPEATS_PER_IMAGE = 3
SUBSET_SIZE = 5
SUBSET_REPEATS = 10
DETECTOR_SUBSET_REPEATS = 3


def command_output(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
        return result.stdout.strip()
    except OSError:
        return ""


def software_versions():
    return {
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
    }


def load_image(image_id):
    path = IMAGE_DIR / f"{image_id}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def validate_reproducibility(image_ids, versions, timing_images):
    """Validate current preprocessing separately from all timed regions."""
    rows = []
    for image_number, image_id in enumerate(image_ids, start=1):
        image = load_image(image_id)
        if image_number <= N_DETECTOR_IMAGES:
            timing_images[image_id] = image
        for pipeline in AVAILABLE_PIPELINES:
            first = preprocess(image, pipeline)
            second = preprocess(image, pipeline)
            shape_ok = first.shape == image.shape and second.shape == image.shape
            dtype_ok = first.dtype == image.dtype and second.dtype == image.dtype
            channels_ok = (
                first.ndim == 3 and first.shape[2] == 3
                and second.ndim == 3 and second.shape[2] == 3
            )
            equal = bool(np.array_equal(first, second))
            rows.append({
                "image_id": image_id,
                "pipeline": pipeline,
                "array_equal": equal,
                "shape_valid": bool(shape_ok),
                "dtype_valid": bool(dtype_ok),
                "channels_valid": bool(channels_ok),
                "success": bool(equal and shape_ok and dtype_ok and channels_ok),
                "input_shape": list(image.shape),
                "input_dtype": str(image.dtype),
                "output_shape": list(first.shape),
                "output_dtype": str(first.dtype),
                "output_channels": int(first.shape[2]) if first.ndim == 3 else None,
            })
        if image_number % 50 == 0:
            print(f"Reproducibility validation: {image_number}/{len(image_ids)} images", flush=True)

    report = {
        "purpose": "In-memory reproducibility of the current centralized preprocessing implementation.",
        "historical_output_identity": (
            "This validates the current preprocessing implementation; it does not establish "
            "byte-for-byte identity with preprocessing outputs from historical evaluation runs."
        ),
        "image_ids": image_ids,
        "pipeline_names": list(AVAILABLE_PIPELINES),
        "expected_comparisons": len(image_ids) * len(AVAILABLE_PIPELINES),
        "successful_comparisons": sum(row["success"] for row in rows),
        "failure_count": sum(not row["success"] for row in rows),
        "software_versions": versions,
        "opencv_threads": cv2.getNumThreads(),
        "results": rows,
    }
    (OUT / "preprocessing_reproducibility.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"Reproducibility checks: {report['successful_comparisons']}/"
        f"{report['expected_comparisons']} passed; failures={report['failure_count']}",
        flush=True,
    )
    if report["failure_count"]:
        raise RuntimeError("Reproducibility validation failed; see its report.")


def summary_row(stage, name, values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "stage": stage,
        "name": name,
        "n": int(values.size),
        "median_ms": float(np.median(values)),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "p5_ms": float(np.percentile(values, 5)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def timed_preprocessing(image_ids, images):
    """Time centralized preprocess() in rotating, interleaved order."""
    for pipeline in AVAILABLE_PIPELINES:
        for _ in range(WARMUPS):
            preprocess(images[image_ids[0]], pipeline)

    samples = {name: [] for name in AVAILABLE_PIPELINES}
    by_image = {name: {image_id: [] for image_id in image_ids}
                for name in AVAILABLE_PIPELINES}
    for repeat in range(PREPROCESS_REPEATS_PER_IMAGE):
        shift_images = repeat % len(image_ids)
        image_order = image_ids[shift_images:] + image_ids[:shift_images]
        for image_number, image_id in enumerate(image_order):
            shift = (repeat + image_number) % len(AVAILABLE_PIPELINES)
            order = AVAILABLE_PIPELINES[shift:] + AVAILABLE_PIPELINES[:shift]
            for pipeline in order:
                start = time.perf_counter()
                preprocess(images[image_id], pipeline)
                elapsed = (time.perf_counter() - start) * 1000.0
                samples[pipeline].append(elapsed)
                by_image[pipeline][image_id].append(elapsed)
        if (repeat + 1) % 5 == 0:
            print(f"Preprocessing timed rounds: {repeat + 1}/{PREPROCESS_REPEATS_PER_IMAGE}", flush=True)

    # Repeat a fixed subset outside the main measurements for stability checks.
    checks = []
    subset_ids = image_ids[:SUBSET_SIZE]
    for pipeline in AVAILABLE_PIPELINES:
        primary = [value for image_id in subset_ids
                   for value in by_image[pipeline][image_id][:SUBSET_REPEATS]]
        repeated = []
        for repeat in range(SUBSET_REPEATS):
            for image_number, image_id in enumerate(subset_ids):
                shift = (repeat + image_number) % len(AVAILABLE_PIPELINES)
                for name in (AVAILABLE_PIPELINES[shift:] + AVAILABLE_PIPELINES[:shift]):
                    if name == pipeline:
                        start = time.perf_counter()
                        preprocess(images[image_id], name)
                        repeated.append((time.perf_counter() - start) * 1000.0)
        first_median = float(np.median(primary))
        second_median = float(np.median(repeated))
        delta = abs(second_median - first_median) / first_median * 100.0
        checks.append({
            "stage": "preprocessing", "name": pipeline,
            "primary_n": len(primary), "repeat_n": len(repeated),
            "primary_median_ms": first_median, "repeat_median_ms": second_median,
            "absolute_median_change_percent": delta,
            "within_10_percent": bool(delta <= 10.0),
        })
    return samples, checks


def make_retinaface_model():
    torch.set_grad_enabled(False)
    cudnn.benchmark = False
    model = retina_collector.RetinaFace(cfg=retina_collector.cfg_re50, phase="test")
    model = retina_collector.load_model(model, retina_collector.CHECKPOINT)
    model.eval()
    return model.to(torch.device("cpu"))


def time_detector(name, detector, raw_images, gamma_images):
    """Time collector inference functions without preprocessing or file loading."""
    if name == "RetinaFace ResNet50":
        infer = lambda image: retina_collector.predict(detector, image)
    else:
        def infer(image):
            height, width = image.shape[:2]
            detector.setInputSize((width, height))
            return detector.detect(image)

    for _ in range(WARMUPS):
        infer(raw_images[0])
    for _ in range(WARMUPS):
        infer(gamma_images[0])

    raw_times = []
    for _ in range(DETECTOR_REPEATS_PER_IMAGE):
        for image in raw_images:
            start = time.perf_counter()
            infer(image)
            raw_times.append((time.perf_counter() - start) * 1000.0)
    gamma_times = []
    for _ in range(DETECTOR_REPEATS_PER_IMAGE):
        for image in gamma_images:
            start = time.perf_counter()
            infer(image)
            gamma_times.append((time.perf_counter() - start) * 1000.0)

    checks = []
    for label, all_values, subset in (
        (f"{name} Raw", raw_times, raw_images[:SUBSET_SIZE]),
        (f"{name} Gamma", gamma_times, gamma_images[:SUBSET_SIZE]),
    ):
        primary = all_values[:len(subset) * DETECTOR_REPEATS_PER_IMAGE]
        repeated = []
        for _ in range(DETECTOR_SUBSET_REPEATS):
            for image in subset:
                start = time.perf_counter()
                infer(image)
                repeated.append((time.perf_counter() - start) * 1000.0)
        a, b = float(np.median(primary)), float(np.median(repeated))
        change = abs(b - a) / a * 100.0
        checks.append({
            "stage": "detector", "name": label,
            "primary_n": len(primary), "repeat_n": len(repeated),
            "primary_median_ms": a, "repeat_median_ms": b,
            "absolute_median_change_percent": change,
            "within_10_percent": bool(change <= 10.0),
        })
    return raw_times, gamma_times, checks


def system_details():
    hardware = command_output(["system_profiler", "SPHardwareDataType"])
    def field(pattern):
        match = re.search(pattern, hardware, re.MULTILINE)
        return match.group(1) if match else "unavailable"
    return {
        "computer_model": field(r"^\s*Model Name:\s*(.+)$"),
        "chip": field(r"^\s*Chip:\s*(.+)$"),
        "memory": field(r"^\s*Memory:\s*(.+)$"),
        "os": platform.platform(),
        "power_state": command_output(["pmset", "-g", "batt"]) or "unavailable",
    }


def write_readme(versions, system, rows, checks, cv_threads, torch_threads):
    high_cv = [row for row in rows
               if row["mean_ms"] and row["std_ms"] / row["mean_ms"] > 0.20]
    misses = [row for row in checks if not row["within_10_percent"]]
    lines = [
        "CPU Latency Measurements", "", "Hardware and software",
        f"- Computer: {system['computer_model']}",
        f"- Chip: {system['chip']}", f"- Memory: {system['memory']}",
        f"- OS: {system['os']}", f"- Power state at start: {system['power_state']}",
        f"- Python/OpenCV/torch/numpy/pandas: {versions['python']} / {versions['opencv']} / {versions['torch']} / {versions['numpy']} / {versions['pandas']}",
        f"- OpenCV threads: {cv_threads} (captured default, then explicitly set).",
        f"- PyTorch CPU threads: {torch_threads} (captured default, then explicitly set).",
        "", "Settings",
        f"- Reproducibility: first {N_VALIDATION_IDS} evaluation IDs × all {len(AVAILABLE_PIPELINES)} pipelines; 2 calls/pair, untimed.",
        f"- Preprocessing latency: first {N_PREPROCESS_IMAGES} evaluation IDs; {WARMUPS} warmups/pipeline and {PREPROCESS_REPEATS_PER_IMAGE} timed runs/image/pipeline; decoded once and held in memory.",
        f"- Detector latency: first {N_DETECTOR_IMAGES} IDs for Raw and {N_PREPROCESS_IMAGES} Gamma images; {WARMUPS} warmup inferences/input family and {DETECTOR_REPEATS_PER_IMAGE} timed runs/image.",
        "- Image loading is excluded from all timed regions. Preprocessing time includes every operation inside centralized preprocess(), including color conversions.",
        "- Detector time calls the RetinaFace collector's predict() and YuNet collector's setInputSize()/detect() path; includes detector preparation/forward/decode/NMS where those functions perform them. Gamma preparation occurs before timing.",
        f"- RetinaFace: CPU, confidence {retina_collector.CONFIDENCE_THRESHOLD}, top-K {retina_collector.TOP_K}, NMS {retina_collector.NMS_THRESHOLD}, keep-top-K {retina_collector.KEEP_TOP_K}.",
        f"- YuNet: CPU, confidence {YUNET_CONFIDENCE_THRESHOLD}, NMS {YUNET_NMS_THRESHOLD}, top-K {YUNET_TOP_K}.",
        "- Total-cost table adds each pipeline's preprocessing median to the measured Raw detector median; the Gamma pipeline uses its measured Gamma detector median. These detector values are reference estimates and not per-pipeline detector measurements.",
        "- In-memory reproducibility checks validate the current preprocessing implementation, not byte-for-byte identity with preprocessing outputs from historical evaluation runs.",
        "", "Variance and repeat checks",
        f"- Rows with coefficient of variation >20%: {len(high_cv)}.",
    ]
    for row in high_cv:
        lines.append(f"  - {row['stage']} / {row['name']}: CV {row['std_ms'] / row['mean_ms']:.1%}.")
    lines.append(f"- Small-subset medians within 10%: {len(checks) - len(misses)}/{len(checks)}.")
    for row in misses:
        lines.append(f"  - {row['stage']} / {row['name']}: {row['absolute_median_change_percent']:.1f}% median change.")
    if not high_cv:
        lines.append("- No latency row exceeded 20% CV.")
    if not misses:
        lines.append("- All subset-repeat medians agreed within 10%.")
    lines += ["", "No accuracy evaluation was run. Existing project code and results were not modified."]
    (OUT / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    deliverables = (
        "preprocessing_reproducibility.json", "latency_results.csv",
        "total_cost.csv", "latency_repeatability.csv", "README.txt",
    )
    existing = [name for name in deliverables if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite files: {existing}")

    versions = software_versions()
    system = system_details()
    cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(cv_threads)
    cv_threads = cv2.getNumThreads()
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(torch_threads)
    image_ids = json.loads(EVALUATION_IDS_FILE.read_text(encoding="utf-8"))[:N_VALIDATION_IDS]
    if len(image_ids) != N_VALIDATION_IDS:
        raise ValueError("Evaluation split contains fewer than 500 IDs.")

    timing_images = {}
    print("Starting separate preprocessing reproducibility validation.", flush=True)
    validate_reproducibility(image_ids, versions, timing_images)

    detector_ids = image_ids[:N_DETECTOR_IMAGES]
    for image_id in detector_ids:
        if image_id not in timing_images:
            timing_images[image_id] = load_image(image_id)
    raw_detector_images = [timing_images[i] for i in detector_ids]
    timing_ids = image_ids[:N_PREPROCESS_IMAGES]

    print("Starting interleaved preprocessing latency run.", flush=True)
    preprocessing_samples, checks = timed_preprocessing(timing_ids, timing_images)
    rows = [summary_row("preprocessing", name, values)
            for name, values in preprocessing_samples.items()]

    # Gamma variants are prepared in memory before the detector timer starts.
    gamma_images = [preprocess(image, "Gamma")
                    for image in raw_detector_images[:N_PREPROCESS_IMAGES]]
    model = make_retinaface_model()
    yunet = cv2.FaceDetectorYN_create(
        str(YUNET_MODEL), "", (320, 320), YUNET_CONFIDENCE_THRESHOLD,
        YUNET_NMS_THRESHOLD, YUNET_TOP_K,
        cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
    )
    detector_values = {}
    for name, detector in (("RetinaFace ResNet50", model), ("YuNet", yunet)):
        print(f"Timing {name} on Raw and Gamma images.", flush=True)
        raw, gamma, detector_checks = time_detector(
            name, detector, raw_detector_images, gamma_images
        )
        checks.extend(detector_checks)
        detector_values[(name, "Raw")] = raw
        detector_values[(name, "Gamma")] = gamma
        rows.append(summary_row("detector", f"{name} Raw", raw))
        rows.append(summary_row("detector", f"{name} Gamma", gamma))

    columns = ["stage", "name", "n", "median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(OUT / "latency_results.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "latency_repeatability.csv", index=False)

    costs = []
    for detector_name in ("RetinaFace ResNet50", "YuNet"):
        raw_median = float(np.median(detector_values[(detector_name, "Raw")]))
        gamma_median = float(np.median(detector_values[(detector_name, "Gamma")]))
        for pipeline in AVAILABLE_PIPELINES:
            pre_median = float(frame.loc[
                (frame.stage == "preprocessing") & (frame.name == pipeline), "median_ms"
            ].iloc[0])
            detector_median = gamma_median if pipeline == "Gamma" else raw_median
            costs.append({
                "pipeline": pipeline, "detector": detector_name,
                "preprocessing_median_ms": pre_median,
                "detector_median_ms": detector_median,
                "detector_reference": "Gamma measured subset" if pipeline == "Gamma" else "Raw measured set",
                "estimated_total_median_ms": pre_median + detector_median,
            })
    pd.DataFrame(costs).to_csv(OUT / "total_cost.csv", index=False)
    write_readme(versions, system, rows, checks, cv_threads, torch_threads)
    print(f"All new reports saved under {OUT}.", flush=True)


if __name__ == "__main__":
    main()
