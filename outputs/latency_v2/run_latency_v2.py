"""Three follow-up CPU latency checks using the project's existing code paths."""
from pathlib import Path
import argparse
import csv
import json
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from project_config import (  # noqa: E402
    EVALUATION_IDS_FILE, IMAGE_DIR, RESULTS_DIR, YUNET_MODEL,
    YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K,
    RETINAFACE_CONFIDENCE_THRESHOLD, RETINAFACE_NMS_THRESHOLD,
    RETINAFACE_TOP_K, RETINAFACE_KEEP_TOP_K,
)
from preprocessing import AVAILABLE_PIPELINES, preprocess  # noqa: E402

# These are the functions and constants used by the RetinaFace prediction collector.
RETINAFACE_DIR = PROJECT / "retinaface"
sys.path.insert(0, str(RETINAFACE_DIR))
import collect_retinaface_predictions as retina_collector  # noqa: E402

OUT = Path(__file__).resolve().parent
PIPELINES = tuple(AVAILABLE_PIPELINES)
DETECTORS = ("RetinaFace ResNet50", "YuNet")
IDS = json.loads(EVALUATION_IDS_FILE.read_text(encoding="utf-8"))
SEED = 42027
DETECTOR_CV_THREADS = 10
DETECTOR_TORCH_THREADS = 4
DETECTOR_WARMUPS = 10
DETECTOR_REPEATS = 3
SESSION_PAUSE_SECONDS = 180
THREAD_CONFIGS = ("default", "sequential (setNumThreads(0))")
THREAD_PIPELINES = ("Raw", "Gamma", "CLAHE", "NLM")
THREAD_IMAGES = 5
THREAD_WARMUPS = 5
THREAD_REPEATS = 10
THREAD_PAUSE_SECONDS = 180


def now_string():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def command_output(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, check=False)
        return p.stdout.strip()
    except OSError:
        return "unavailable"


def field(pattern, source):
    match = re.search(pattern, source, re.MULTILINE)
    return match.group(1).strip() if match else "unavailable"


def environment_info():
    hardware = command_output(["system_profiler", "SPHardwareDataType"])
    battery = command_output(["pmset", "-g", "batt"])
    power = command_output(["pmset", "-g"])
    power_custom = command_output(["pmset", "-g", "custom"])
    low_power_lines = [
        line.strip() for line in (power + "\n" + power_custom).splitlines()
        if "lowpowermode" in line.lower()
    ]
    low_power_mode = "off" if any(re.search(r"lowpowermode\s+0\b", line, re.I) for line in low_power_lines) else (
        "on" if any(re.search(r"lowpowermode\s+1\b", line, re.I) for line in low_power_lines) else "unreported"
    )
    return {
        "computer": field(r"^\s*Model Name:\s*(.+)$", hardware),
        "chip": field(r"^\s*Chip:\s*(.+)$", hardware),
        "memory": field(r"^\s*Memory:\s*(.+)$", hardware),
        "os": platform.platform(),
        "opencv_parallel_framework": next(
            (line.strip() for line in cv2.getBuildInformation().splitlines()
             if "Parallel framework" in line), "unavailable"
        ),
        "battery_power": battery,
        "low_power_mode_raw": "; ".join(low_power_lines) or "not reported by pmset",
        "low_power_mode_status": low_power_mode,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
    }


def get_ids(count):
    if len(IDS) < count:
        raise ValueError(f"Evaluation split has fewer than {count} IDs.")
    return IDS[:count]


def load_images(image_ids):
    images = {}
    for image_id in image_ids:
        path = IMAGE_DIR / f"{image_id}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        images[image_id] = image
    return images


def configured_retinaface():
    """Use the existing collector model loader and prediction function."""
    torch.set_num_threads(DETECTOR_TORCH_THREADS)
    torch.set_grad_enabled(False)
    retina_collector.cudnn.benchmark = False
    model = retina_collector.RetinaFace(cfg=retina_collector.cfg_re50, phase="test")
    model = retina_collector.load_model(model, retina_collector.CHECKPOINT)
    model.eval()
    return model.to(torch.device("cpu"))


def configured_yunet():
    return cv2.FaceDetectorYN_create(
        str(YUNET_MODEL), "", (320, 320), YUNET_CONFIDENCE_THRESHOLD,
        YUNET_NMS_THRESHOLD, YUNET_TOP_K,
        cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
    )


def run_inference(detector_name, detector, image):
    """Call the collector inference path and return count plus raw predictions."""
    if detector_name == "RetinaFace ResNet50":
        predictions, _, _, _ = retina_collector.predict(detector, image)
        return len(predictions), predictions

    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    predictions = []
    if faces is not None:
        for face in faces:
            x, y, w, h = face[:4]
            predictions.append({
                "bbox": [float(x), float(y), float(x + w - 1), float(y + h - 1)],
                "confidence": float(face[14]),
            })
    return len(predictions), predictions


def timed_inference(detector_name, detector, image):
    """Match the collector's per-image inference timing scope."""
    if detector_name == "RetinaFace ResNet50":
        count, predictions = run_inference(detector_name, detector, image)
        return count, predictions
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    return (0 if faces is None else len(faces)), None


def stats_row(detector, pipeline, session, values, counts, elapsed_seconds):
    values = np.asarray(values, dtype=np.float64)
    per_image_medians = [float(np.median(v)) for v in counts.values()]
    return {
        "detector": detector,
        "pipeline": pipeline,
        "session": session,
        "n": int(values.size),
        "median_ms": float(np.median(values)),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1)),
        "p5_ms": float(np.percentile(values, 5)),
        "p95_ms": float(np.percentile(values, 95)),
        "median_detections": float(np.median(per_image_medians)),
        "coefficient_of_variation": float(np.std(values, ddof=1) / np.mean(values)),
        "elapsed_seconds": elapsed_seconds,
    }


def detector_session(session, images, processed, detectors, rng):
    rows, order_rows = [], []
    session_started = time.perf_counter()
    for detector_name, detector in detectors:
        # Warm every pipeline ten times on the first image. Warmups are not recorded.
        first_image_id = next(iter(images))
        for pipeline in PIPELINES:
            warm_image = processed[pipeline][first_image_id]
            for _ in range(DETECTOR_WARMUPS):
                run_inference(detector_name, detector, warm_image)

        times = {pipeline: [] for pipeline in PIPELINES}
        detections = {pipeline: {image_id: [] for image_id in images}
                      for pipeline in PIPELINES}
        for repeat in range(DETECTOR_REPEATS):
            order = list(PIPELINES)
            rng.shuffle(order)
            order_rows.append({
                "detector": detector_name,
                "session": session,
                "repeat": repeat + 1,
                "pipeline_order": "|".join(order),
            })
            for pipeline in order:
                for image_id in images:
                    image = processed[pipeline][image_id]
                    start = time.perf_counter()
                    count, _ = timed_inference(detector_name, detector, image)
                    times[pipeline].append((time.perf_counter() - start) * 1000.0)
                    detections[pipeline][image_id].append(count)
            print(
                f"Detector session {session}: {detector_name}, repeat {repeat + 1}/{DETECTOR_REPEATS}",
                flush=True,
            )

        for pipeline in PIPELINES:
            rows.append(stats_row(
                detector_name, pipeline, session, times[pipeline],
                detections[pipeline], time.perf_counter() - session_started,
            ))
    return rows, order_rows, time.perf_counter() - session_started


def detector_part():
    part_started = time.perf_counter()
    part_started_at = now_string()
    cv2.setNumThreads(DETECTOR_CV_THREADS)
    torch.set_num_threads(DETECTOR_TORCH_THREADS)
    actual_cv = cv2.getNumThreads()
    actual_torch = torch.get_num_threads()
    if (actual_cv, actual_torch) != (10, 4):
        raise RuntimeError(f"Detector threads differ from requested 10/4: {actual_cv}/{actual_torch}")

    image_ids = get_ids(20)
    images = load_images(image_ids)
    prep_started = time.perf_counter()
    processed = {pipeline: {} for pipeline in PIPELINES}
    for pipeline in PIPELINES:
        for image_id, image in images.items():
            processed[pipeline][image_id] = preprocess(image, pipeline)
        print(f"Cached 20 processed images for {pipeline}.", flush=True)
    prep_elapsed = time.perf_counter() - prep_started

    retina = configured_retinaface()
    yunet = configured_yunet()
    detectors = ((DETECTORS[0], retina), (DETECTORS[1], yunet))
    all_rows, all_orders, elapsed = [], [], {}
    rng = random.Random(SEED)
    for session in (1, 2):
        print(f"Starting all-pipeline detector session {session}.", flush=True)
        rows, orders, duration = detector_session(
            session, images, processed, detectors, rng
        )
        all_rows.extend(rows)
        all_orders.extend(orders)
        elapsed[str(session)] = duration
        print(f"Detector session {session} elapsed {duration / 60:.2f} minutes.", flush=True)
        if session == 1:
            print("Waiting 180 seconds between detector sessions.", flush=True)
            time.sleep(SESSION_PAUSE_SECONDS)

    result_columns = [
        "detector", "pipeline", "session", "n", "median_ms", "mean_ms",
        "std_ms", "p5_ms", "p95_ms", "median_detections",
    ]
    pd.DataFrame(all_rows, columns=result_columns).to_csv(
        OUT / "detector_latency_all_pipelines.csv", index=False
    )
    pd.DataFrame(all_orders).to_csv(OUT / "detector_pipeline_orders.csv", index=False)
    changes = []
    for detector in DETECTORS:
        for pipeline in PIPELINES:
            a = next(row["median_ms"] for row in all_rows
                     if row["detector"] == detector and row["pipeline"] == pipeline and row["session"] == 1)
            b = next(row["median_ms"] for row in all_rows
                     if row["detector"] == detector and row["pipeline"] == pipeline and row["session"] == 2)
            changes.append({
                "detector": detector, "pipeline": pipeline,
                "session1_median_ms": a, "session2_median_ms": b,
                "percent_change": (b - a) / a * 100.0 if a else np.nan,
            })
    pd.DataFrame(changes).to_csv(OUT / "detector_session_changes.csv", index=False)
    return {
        "started_at": part_started_at,
        "total_elapsed_seconds_including_pause": time.perf_counter() - part_started,
        "elapsed_seconds_by_session": elapsed,
        "preprocessing_cache_seconds": prep_elapsed,
        "pause_seconds": SESSION_PAUSE_SECONDS,
        "ids": image_ids,
        "opencv_threads": actual_cv,
        "torch_threads": actual_torch,
    }


def thread_control_quick_test():
    """Test whether GCD setNumThreads(0) materially slows NLM on one image."""
    image_id = get_ids(1)[0]
    image = load_images([image_id])[image_id]
    tests = []
    # Negative resets OpenCV's default; this build reports the default as ten.
    cv2.setNumThreads(-1)
    default_actual = cv2.getNumThreads()
    default_times = []
    for attempt in range(10):
        start = time.perf_counter()
        preprocess(image, "NLM")
        default_times.append(time.perf_counter() - start)
    tests.append({
        "configuration": "default",
        "requested_call": "cv2.setNumThreads(-1) reset",
        "opencv_threads_reported": default_actual,
        "times_seconds": default_times,
        "median_seconds": float(np.median(default_times)),
    })

    cv2.setNumThreads(0)
    sequential_actual = cv2.getNumThreads()
    sequential_times = []
    for attempt in range(10):
        start = time.perf_counter()
        preprocess(image, "NLM")
        sequential_times.append(time.perf_counter() - start)
    tests.append({
        "configuration": "sequential (setNumThreads(0))",
        "requested_call": "cv2.setNumThreads(0)",
        "opencv_threads_reported": sequential_actual,
        "times_seconds": sequential_times,
        "median_seconds": float(np.median(sequential_times)),
    })
    ratio = tests[1]["median_seconds"] / tests[0]["median_seconds"]
    sequential_works = bool(ratio >= 3.0)
    estimate = None
    if sequential_works:
        # Time three sequential calls as required for the trimmed workload estimate.
        nlm_times = []
        for attempt in range(3):
            start = time.perf_counter()
            preprocess(image, "NLM")
            nlm_times.append(time.perf_counter() - start)
        one_config_calls = 2 * (THREAD_IMAGES * THREAD_REPEATS + THREAD_WARMUPS)
        total_calls = 2 * one_config_calls
        sequential_mean = float(np.mean(nlm_times))
        default_mean = tests[0]["median_seconds"]
        compute_seconds = (sequential_mean + default_mean) * one_config_calls
        pause_seconds = 2 * THREAD_PAUSE_SECONDS
        estimate = {
            "three_sequential_call_seconds": nlm_times,
            "three_call_mean_seconds": sequential_mean,
            "estimated_sequential_calls": one_config_calls,
            "estimated_default_calls": one_config_calls,
            "estimated_total_calls": total_calls,
            "estimated_compute_minutes": compute_seconds / 60.0,
            "scheduled_pause_minutes": pause_seconds / 60.0,
            "estimated_elapsed_minutes_including_pauses": (compute_seconds + pause_seconds) / 60.0,
        }
    report = {
        "image_id": image_id,
        "opencv_parallel_framework": next(
            (line.strip() for line in cv2.getBuildInformation().splitlines()
             if "Parallel framework" in line), "unavailable"
        ),
        "results": tests,
        "sequential_clearly_slower_ratio": ratio,
        "sequential_interpretation": "sequential candidate" if sequential_works else "not clearly slower; Part 2 blocked",
        "sequential_candidate_rule": "at least 3x the default median",
        "nlm_estimate": estimate,
        "completed_at": now_string(),
    }
    # Restore the project's measured default for later detector work.
    cv2.setNumThreads(-1)
    report["opencv_threads_after_restore"] = cv2.getNumThreads()
    (OUT / "thread_control_quick_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in tests:
        print(
            f"{row['configuration']}: median={row['median_seconds']:.4f}s, "
            f"cv2.getNumThreads()={row['opencv_threads_reported']}", flush=True
        )
    print(f"setNumThreads(0) / default median ratio: {ratio:.2f}x", flush=True)
    if estimate:
        print(
            "Three sequential NLM calls: "
            + ", ".join(f"{x:.3f}s" for x in estimate["three_sequential_call_seconds"]),
            flush=True,
        )
        print(
            f"Estimated trimmed Part 2 elapsed time including pauses: "
            f"{estimate['estimated_elapsed_minutes_including_pauses']:.2f} minutes.", flush=True
        )
    else:
        print("No sequential NLM estimate taken because the quick test did not show a several-times slowdown.", flush=True)
    return report


def trimmed_preprocessing_part(repeats=THREAD_REPEATS):
    """Run five-image, four-pipeline timing in default and sequential modes."""
    image_ids = get_ids(THREAD_IMAGES)
    images = load_images(image_ids)
    rows, orders, run_times = [], [], []
    for configuration in THREAD_CONFIGS:
        for session in (1, 2):
            if configuration == "default":
                cv2.setNumThreads(-1)
            else:
                cv2.setNumThreads(0)
            actual = cv2.getNumThreads()
            started_at = now_string()
            started = time.perf_counter()
            for pipeline in THREAD_PIPELINES:
                for _ in range(THREAD_WARMUPS):
                    preprocess(images[image_ids[0]], pipeline)
            samples = {pipeline: [] for pipeline in THREAD_PIPELINES}
            rng = random.Random(SEED + 10 * session + (0 if configuration == "default" else 1000))
            for repeat in range(repeats):
                for image_id in image_ids:
                    order = list(THREAD_PIPELINES)
                    rng.shuffle(order)
                    orders.append({
                        "configuration": configuration,
                        "threads_requested": "default" if configuration == "default" else "setNumThreads(0)",
                        "threads_actual_reported": actual,
                        "session": session,
                        "repeat": repeat + 1,
                        "image_id": image_id,
                        "pipeline_order": "|".join(order),
                    })
                    for pipeline in order:
                        start = time.perf_counter()
                        preprocess(images[image_id], pipeline)
                        samples[pipeline].append((time.perf_counter() - start) * 1000.0)
                if (repeat + 1) % 5 == 0:
                    print(
                        f"Trimmed Part 2 {configuration}, session {session}: {repeat + 1}/{repeats} repeats.",
                        flush=True,
                    )
            duration = time.perf_counter() - started
            run_times.append({
                "configuration": configuration,
                "threads_requested": "default" if configuration == "default" else "setNumThreads(0)",
                "threads_actual_reported": actual,
                "session": session,
                "started_at": started_at,
                "elapsed_seconds": duration,
            })
            for pipeline in THREAD_PIPELINES:
                values = np.asarray(samples[pipeline], dtype=np.float64)
                rows.append({
                    "pipeline": pipeline,
                    "configuration": configuration,
                    "threads_requested": "default" if configuration == "default" else "setNumThreads(0)",
                    "threads_actual_reported": actual,
                    "session": session,
                    "n": len(values),
                    "median_ms": float(np.median(values)),
                    "mean_ms": float(np.mean(values)),
                    "std_ms": float(np.std(values, ddof=1)),
                    "p5_ms": float(np.percentile(values, 5)),
                    "p95_ms": float(np.percentile(values, 95)),
                    "coefficient_of_variation": float(np.std(values, ddof=1) / np.mean(values)),
                })
            print(f"Trimmed Part 2 {configuration}, session {session} took {duration / 60:.2f} minutes.", flush=True)
            if session == 1:
                print(f"Waiting {THREAD_PAUSE_SECONDS} seconds before the second {configuration} session.", flush=True)
                time.sleep(THREAD_PAUSE_SECONDS)

    comparisons = []
    for configuration in THREAD_CONFIGS:
        for pipeline in THREAD_PIPELINES:
            a = next(r["median_ms"] for r in rows if r["configuration"] == configuration and r["session"] == 1 and r["pipeline"] == pipeline)
            b = next(r["median_ms"] for r in rows if r["configuration"] == configuration and r["session"] == 2 and r["pipeline"] == pipeline)
            change = abs(b - a) / a * 100.0 if a else np.nan
            comparisons.append({
                "pipeline": pipeline,
                "configuration": configuration,
                "threads_actual_reported": next(r["threads_actual_reported"] for r in rows if r["configuration"] == configuration and r["session"] == 1 and r["pipeline"] == pipeline),
                "session1_median_ms": a,
                "session2_median_ms": b,
                "median_change_ms": abs(b - a) if min(a, b) < 1.0 else np.nan,
                "median_change_percent": change if min(a, b) >= 1.0 else np.nan,
                "within_10_percent": bool(change <= 10.0) if np.isfinite(change) else False,
            })
    pd.DataFrame(rows).to_csv(OUT / "preprocessing_thread_latency_trimmed.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "preprocessing_thread_changes_trimmed.csv", index=False)
    pd.DataFrame(orders).to_csv(OUT / "preprocessing_pipeline_orders_trimmed.csv", index=False)
    pd.DataFrame(run_times).to_csv(OUT / "preprocessing_thread_run_times_trimmed.csv", index=False)
    return {
        "rows": rows, "comparisons": comparisons, "run_times": run_times,
        "repeats": repeats,
        "total_elapsed_seconds_including_pauses": (
            sum(row["elapsed_seconds"] for row in run_times)
            + THREAD_PAUSE_SECONDS * len(THREAD_CONFIGS)
        ),
    }
    report = {
        "image_id": image_id,
        "opencv_threads_requested": 1,
        "opencv_threads_actual": actual,
        "three_call_seconds": times,
        "mean_call_seconds": mean_seconds,
        "estimated_nlm_calls_at_20_repeats": NLM_TOTAL_CALLS_AT_20,
        "estimated_total_minutes": estimate_seconds / 60.0,
        "estimate_includes": "timed NLM-containing pipelines and 5 warmups for each of 3 thread settings × 2 sessions",
        "completed_at": now_string(),
    }
    (OUT / "nlm_runtime_estimate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Estimated Part 2 NLM work: {estimate_seconds / 60:.1f} minutes.", flush=True)
    return report


def compare_saved_predictions_part():
    """Run the optional five-image collector comparison last."""
    started = time.perf_counter()
    cv2.setNumThreads(DETECTOR_CV_THREADS)
    torch.set_num_threads(DETECTOR_TORCH_THREADS)
    if cv2.getNumThreads() != 10 or torch.get_num_threads() != 4:
        raise RuntimeError("Detector thread settings are not 10 OpenCV / 4 Torch.")
    image_ids = get_ids(5)
    missing = []
    for pipeline in PIPELINES:
        missing.extend([
            RESULTS_DIR / f"retinaface_evaluation_predictions_{pipeline}_topk{RETINAFACE_TOP_K}.json",
            RESULTS_DIR / f"yunet_evaluation_predictions_{pipeline}_topk{YUNET_TOP_K}.json",
        ])
    missing = [path for path in missing if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing saved prediction files: " + ", ".join(str(x) for x in missing))
    images = load_images(image_ids)
    processed = {pipeline: {image_id: preprocess(images[image_id], pipeline)
                            for image_id in image_ids}
                 for pipeline in PIPELINES}
    retina = configured_retinaface()
    yunet = configured_yunet()
    detectors = ((DETECTORS[0], retina), (DETECTORS[1], yunet))
    rows = []
    for detector_name, detector in detectors:
        for pipeline in PIPELINES:
            prediction_path = (
                RESULTS_DIR / f"retinaface_evaluation_predictions_{pipeline}_topk{RETINAFACE_TOP_K}.json"
                if detector_name == DETECTORS[0]
                else RESULTS_DIR / f"yunet_evaluation_predictions_{pipeline}_topk{YUNET_TOP_K}.json"
            )
            saved = json.loads(prediction_path.read_text(encoding="utf-8"))
            for image_id in image_ids:
                current_count, current = run_inference(
                    detector_name, detector, processed[pipeline][image_id]
                )
                old = saved[str(image_id)]
                current_order = np.argsort(
                    -np.asarray([d["confidence"] for d in current]), kind="stable"
                )
                saved_order = np.argsort(
                    -np.asarray([d["confidence"] for d in old]), kind="stable"
                )
                current_top = [current[i] for i in current_order[:10]]
                saved_top = [old[i] for i in saved_order[:10]]
                compared = min(len(current_top), len(saved_top))
                if compared:
                    score_diff = max(abs(current_top[i]["confidence"] - saved_top[i]["confidence"])
                                     for i in range(compared))
                    box_diff = max(abs(float(current_top[i]["bbox"][j]) - float(saved_top[i]["bbox"][j]))
                                   for i in range(compared) for j in range(4))
                else:
                    score_diff = 0.0
                    box_diff = 0.0
                rows.append({
                    "detector": detector_name,
                    "pipeline": pipeline,
                    "image_id": image_id,
                    "saved_count": len(old),
                    "current_count": current_count,
                    "absolute_count_difference": abs(len(old) - current_count),
                    "top_detections_compared": compared,
                    "max_abs_score_difference_top10": score_diff,
                    "max_abs_box_coordinate_difference_top10": box_diff,
                })
            print(f"Saved-detection comparison: {detector_name}/{pipeline} done.", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "saved_detection_comparison.csv", index=False)
    summary = {
        "comparisons": len(rows),
        "maximum_absolute_count_difference": int(max(r["absolute_count_difference"] for r in rows)),
        "maximum_absolute_score_difference_top10": float(max(r["max_abs_score_difference_top10"] for r in rows)),
        "maximum_absolute_box_coordinate_difference_top10": float(max(r["max_abs_box_coordinate_difference_top10"] for r in rows)),
        "no_tolerance_assumed": True,
        "elapsed_seconds": time.perf_counter() - started,
        "completed_at": now_string(),
    }
    (OUT / "saved_detection_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_readme(env, detector_info=None, quick_info=None, thread_info=None, match_info=None):
    lines = [
        "CPU Latency Follow-up (v2)", "",
        "Hardware and power",
        f"- Computer: {env['computer']}; chip: {env['chip']}; memory: {env['memory']}; OS: {env['os']}.",
        f"- Power/battery: {env['battery_power'].replace(chr(10), '; ')}",
        f"- Low Power Mode: {env['low_power_mode_status']} ({env['low_power_mode_raw']}).",
        "",
        "Software/thread settings",
        f"- Python {env['python']}; OpenCV {env['opencv']}; PyTorch {env['torch']}; NumPy {env['numpy']}; pandas {env['pandas']}.",
        f"- OpenCV parallel framework: {env['opencv_parallel_framework']}; this GCD build does not support positive cv2.setNumThreads values, so getNumThreads remains 10 for requests 1, 4, and 10. The tested setNumThreads(0) configuration reports 1 and was 3.55x slower on the quick NLM check.",
        "- Detector sessions: OpenCV threads set and confirmed at 10; PyTorch CPU threads set and confirmed at 4; device explicitly CPU.",
        "- Detector timing remains OpenCV 10 / PyTorch 4 threads; Part 2 varies preprocessing only.",
        "- RetinaFace uses the collector's `predict()` function and configured CPU ResNet50 model. YuNet uses the collector's `FaceDetectorYN` configuration, `setInputSize()`, and `detect()` path.",
        f"- Detector settings: RetinaFace confidence={RETINAFACE_CONFIDENCE_THRESHOLD}, top-K={RETINAFACE_TOP_K}, NMS={RETINAFACE_NMS_THRESHOLD}, keep-top-K={RETINAFACE_KEEP_TOP_K}; YuNet confidence={YUNET_CONFIDENCE_THRESHOLD}, NMS={YUNET_NMS_THRESHOLD}, top-K={YUNET_TOP_K}.",
        "",
        "Part 1: detector latency across all pipelines",
        "- First 20 evaluation images were decoded once; all 12 pipeline outputs were prepared once and retained in memory before timing.",
        f"- Each session used {DETECTOR_WARMUPS} warmups per pipeline and {DETECTOR_REPEATS} timed runs per image/pipeline; pipeline orders were shuffled with a fixed seed and saved.",
        f"- A {SESSION_PAUSE_SECONDS}-second pause separated the two full sessions.",
    ]
    if detector_info:
        lines.append(f"- Part 1 total runtime including the pause: {detector_info['total_elapsed_seconds_including_pause'] / 60:.2f} minutes; preprocessing cache creation: {detector_info['preprocessing_cache_seconds']:.2f} seconds; session runtimes: {detector_info['elapsed_seconds_by_session']} seconds.")
    lines += ["", "Part 2: preprocessing thread and drift check"]
    if quick_info:
        for result in quick_info["results"]:
            lines.append(
                f"- Quick NLM test, {result['configuration']}: median {result['median_seconds']:.4f} s; "
                f"cv2.getNumThreads() reported {result['opencv_threads_reported']}."
            )
        lines.append(
            f"- setNumThreads(0)/default median ratio: {quick_info['sequential_clearly_slower_ratio']:.2f}x; "
            f"interpretation: {quick_info['sequential_interpretation']}."
        )
        if quick_info.get("nlm_estimate"):
            estimate = quick_info["nlm_estimate"]
            lines.append(
                f"- Three sequential NLM calls averaged {estimate['three_call_mean_seconds']:.4f} s; "
                f"estimated trimmed Part 2 elapsed time including pauses: "
                f"{estimate['estimated_elapsed_minutes_including_pauses']:.2f} min."
            )
    if thread_info:
        lines.append(
            f"- Trimmed workload: first {THREAD_IMAGES} evaluation IDs; pipelines "
            f"{', '.join(THREAD_PIPELINES)}; {THREAD_WARMUPS} warmups and "
            f"{thread_info['repeats']} timed repeats per image, shuffled round-robin."
        )
        lines.append(f"- Part 2 total runtime including pauses: {thread_info['total_elapsed_seconds_including_pauses'] / 60:.2f} minutes.")
        for config in THREAD_CONFIGS:
            rows = [r for r in thread_info["comparisons"] if r["configuration"] == config]
            actual = sorted({r["threads_actual_reported"] for r in rows})
            passed = all(r["within_10_percent"] for r in rows)
            lines.append(
                f"- {config} (getNumThreads={actual}): every selected pipeline's repeat change within 10% = "
                f"{passed} ({sum(r['within_10_percent'] for r in rows)}/{len(rows)})."
            )
        lines.append(f"- Part 2 run times by session: {thread_info['run_times']}.")
    elif quick_info:
        if quick_info["sequential_interpretation"] != "sequential candidate":
            lines.append("- Stopped: the sequential candidate was not several times slower; no trimmed thread comparison was run.")
        elif quick_info.get("nlm_estimate") and quick_info["nlm_estimate"]["estimated_elapsed_minutes_including_pauses"] > 10.0:
            lines.append("- Stopped for user direction because the estimated run exceeds 10 minutes.")
        else:
            lines.append("- The trimmed thread sessions have not started yet.")
    if match_info:
        lines += ["", "Part 3: current inference compared with saved detections",
                  f"- Compared {match_info['comparisons']} detector/pipeline/image rows (first five IDs). No tolerance was assumed.",
                  f"- Part 3 runtime: {match_info['elapsed_seconds'] / 60:.2f} minutes.",
                  f"- Maximum count difference: {match_info['maximum_absolute_count_difference']}; maximum top-10 score difference: {match_info['maximum_absolute_score_difference_top10']:.12g}; maximum top-10 box-coordinate difference: {match_info['maximum_absolute_box_coordinate_difference_top10']:.12g}."]

    high_cv = []
    detector_csv = OUT / "detector_latency_all_pipelines.csv"
    prep_csv = OUT / "preprocessing_thread_latency_trimmed.csv"
    if detector_csv.exists():
        frame = pd.read_csv(detector_csv)
        for _, row in frame.iterrows():
            if row.mean_ms and row.std_ms / row.mean_ms > 0.20:
                high_cv.append(f"detector {row.detector} / {row.pipeline} / session {row.session}: {row.std_ms / row.mean_ms:.1%}")
    if prep_csv.exists():
        frame = pd.read_csv(prep_csv)
        for _, row in frame.iterrows():
            if row.mean_ms and row.std_ms / row.mean_ms > 0.20:
                high_cv.append(f"preprocessing {row.pipeline} / {row.configuration} / session {row.session}: {row.std_ms / row.mean_ms:.1%}")
    lines += ["", "Rows with coefficient of variation above 20%"]
    lines += [f"- {row}" for row in high_cv] if high_cv else ["- None."]
    lines += ["", "No accuracy evaluation or bootstrap was run. Existing project code and results were not modified."]
    (OUT / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True,
                        choices=["detector", "quick", "threads", "compare"])
    parser.add_argument("--repeats", type=int, default=THREAD_REPEATS)
    args = parser.parse_args()
    env = environment_info()
    info_path = OUT / "environment.json"
    info_path.write_text(json.dumps(env, indent=2), encoding="utf-8")

    if args.phase == "detector":
        info = detector_part()
        info["completed_at"] = now_string()
        (OUT / "detector_run_times.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        write_readme(env, detector_info=info)
    elif args.phase == "quick":
        quick = thread_control_quick_test()
        detector_info = json.loads((OUT / "detector_run_times.json").read_text())
        write_readme(env, detector_info=detector_info, quick_info=quick)
    elif args.phase == "threads":
        quick = json.loads((OUT / "thread_control_quick_test.json").read_text())
        if quick["sequential_interpretation"] != "sequential candidate":
            raise RuntimeError("Part 2 blocked: setNumThreads(0) was not clearly slower.")
        estimate = quick["nlm_estimate"]
        if estimate and estimate["estimated_elapsed_minutes_including_pauses"] > 10.0:
            raise RuntimeError("Part 2 estimate exceeds 10 minutes; ask before reducing repeats.")
        result = trimmed_preprocessing_part(args.repeats)
        write_readme(
            env,
            detector_info=json.loads((OUT / "detector_run_times.json").read_text()),
            quick_info=quick, thread_info=result,
        )
    else:
        summary = compare_saved_predictions_part()
        quick = json.loads((OUT / "thread_control_quick_test.json").read_text())
        run_times = pd.read_csv(OUT / "preprocessing_thread_run_times_trimmed.csv").to_dict(orient="records")
        write_readme(
            env,
            detector_info=json.loads((OUT / "detector_run_times.json").read_text()),
            quick_info=quick,
            thread_info={
                "repeats": THREAD_REPEATS,
                "comparisons": pd.read_csv(OUT / "preprocessing_thread_changes_trimmed.csv").to_dict(orient="records"),
                "run_times": run_times,
                "total_elapsed_seconds_including_pauses": float(
                    sum(r["elapsed_seconds"] for r in run_times)
                    + THREAD_PAUSE_SECONDS * len(THREAD_CONFIGS)
                ),
            },
            match_info=summary,
        )


if __name__ == "__main__":
    main()
