"""Tuning-only NLM strength sensitivity analysis using project evaluators."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import importlib.util
import json
import os
import sys
import time

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn

PROJECT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

from project_config import (  # noqa: E402
    DATA_DIR, EVALUATION_IDS_FILE, IMAGE_DIR, LABEL_DIR, RESULTS_DIR,
    TUNING_IDS_FILE, RETINAFACE_CONFIDENCE_THRESHOLD, RETINAFACE_TOP_K,
    RETINAFACE_NMS_THRESHOLD, RETINAFACE_KEEP_TOP_K,
    YUNET_CONFIDENCE_THRESHOLD, YUNET_NMS_THRESHOLD, YUNET_TOP_K, YUNET_MODEL,
)
from preprocessing import gamma_correction, preprocess  # noqa: E402
import evaluate_retinaface as retina_evaluator  # noqa: E402
import evaluate_yunet as yunet_evaluator  # noqa: E402

RETINAFACE_DIR = PROJECT / "retinaface"
sys.path.insert(0, str(RETINAFACE_DIR))
import collect_retinaface_predictions as retina_collector  # noqa: E402

BOOTSTRAP_SOURCE = Path(
    "/Users/sreyans/Documents/Codex/2026-12-07/"
    "referenced-chatgpt-conversation-this-is-an/outputs/bootstrap/run_bootstrap.py"
)
STRENGTHS = (3, 5, 10)
PIPELINES = ("NLM", "Gamma_NLM", "NLM_Gamma")
SEED = 42
N_RESAMPLES = 1000
BOOTSTRAP_CHUNK = 4
EXPECTED_TUNING_IDS = 100
STOP_DEADLINE = datetime(2026, 12, 8, 2, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
DETECTORS = ("RetinaFace ResNet50", "YuNet")


def now_local():
    return datetime.now(ZoneInfo("Asia/Kolkata"))


def check_stop_time():
    if now_local() >= STOP_DEADLINE:
        raise TimeoutError(
            f"Experiment cutoff reached at {STOP_DEADLINE.isoformat()}; stopping further work."
        )


def read_ids_and_assert_disjoint():
    tuning_ids = json.loads(TUNING_IDS_FILE.read_text(encoding="utf-8"))
    evaluation_ids = json.loads(EVALUATION_IDS_FILE.read_text(encoding="utf-8"))[:500]
    if len(tuning_ids) != EXPECTED_TUNING_IDS:
        raise ValueError(f"Expected 100 saved tuning IDs, found {len(tuning_ids)}.")
    overlap = set(tuning_ids).intersection(evaluation_ids)
    if overlap:
        raise RuntimeError(
            "Tuning/evaluation overlap detected; stopping before experiment: "
            + ", ".join(map(str, sorted(overlap, key=int)))
        )
    return tuning_ids, evaluation_ids


def condition_specs():
    specs = [
        {"key": "Raw", "pipeline": "Raw", "h": None},
        {"key": "Gamma", "pipeline": "Gamma", "h": None},
    ]
    for strength in STRENGTHS:
        for pipeline in PIPELINES:
            specs.append({
                "key": f"{pipeline}_h{strength}",
                "pipeline": pipeline,
                "h": strength,
            })
    return specs


def denoise(image, strength):
    """Use the project's colored NLM parameters with the requested strength."""
    return cv2.fastNlMeansDenoisingColored(
        image, None, strength, strength, 7, 21
    )


def make_processed_image(image, pipeline, strength=None):
    """Apply the same operation order as preprocessing.py for one condition."""
    if pipeline == "Raw":
        return image.copy(), None
    if pipeline == "Gamma":
        return gamma_correction(image), None
    if strength not in STRENGTHS:
        raise ValueError(f"Invalid NLM strength: {strength}")

    if pipeline == "NLM":
        start = time.perf_counter()
        result = denoise(image, strength)
        return result, (time.perf_counter() - start) * 1000.0
    if pipeline == "Gamma_NLM":
        gamma_image = gamma_correction(image)
        start = time.perf_counter()
        result = denoise(gamma_image, strength)
        return result, (time.perf_counter() - start) * 1000.0
    if pipeline == "NLM_Gamma":
        start = time.perf_counter()
        denoised = denoise(image, strength)
        elapsed = (time.perf_counter() - start) * 1000.0
        return gamma_correction(denoised), elapsed
    raise ValueError(f"Unsupported sensitivity pipeline: {pipeline}")


def load_images(image_ids):
    images = {}
    for image_id in image_ids:
        path = IMAGE_DIR / f"{image_id}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        images[image_id] = image
    return images


def make_retinaface():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    cudnn.benchmark = False
    net = retina_collector.RetinaFace(cfg=retina_collector.cfg_re50, phase="test")
    net = retina_collector.load_model(net, retina_collector.CHECKPOINT)
    net.eval()
    return net.to(torch.device("cpu"))


def make_yunet():
    return cv2.FaceDetectorYN_create(
        str(YUNET_MODEL), "", (320, 320), YUNET_CONFIDENCE_THRESHOLD,
        YUNET_NMS_THRESHOLD, YUNET_TOP_K,
        cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
    )


def predict_yunet(detector, image):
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
    return predictions


def prediction_filename(detector, condition):
    prefix = "retinaface" if detector == DETECTORS[0] else "yunet"
    topk = RETINAFACE_TOP_K if detector == DETECTORS[0] else YUNET_TOP_K
    return f"{prefix}_tuning_predictions_{condition}_topk{topk}.json"


def save_predictions(detector_name, condition, predictions):
    path = OUT / prediction_filename(detector_name, condition)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(predictions, handle, separators=(",", ":"))
    return path


def evaluate_saved_predictions(detector_name, path, tuning_ids):
    evaluator = retina_evaluator if detector_name == DETECTORS[0] else yunet_evaluator
    saved = json.loads(path.read_text(encoding="utf-8"))
    if list(saved) != [str(image_id) for image_id in tuning_ids]:
        raise ValueError(f"Prediction IDs/order mismatch in {path.name}.")
    ground_truths = {
        str(image_id): evaluator.load_ground_truth(str(image_id))
        for image_id in tuning_ids
    }
    flattened = []
    for image_id, image_predictions in saved.items():
        for item in image_predictions:
            flattened.append({
                "image_id": image_id,
                "bbox": item["bbox"],
                "confidence": item["confidence"],
            })
    ap, _, _, total_gt = evaluator.calculate_ap(flattened, ground_truths)
    return float(ap), total_gt, saved, ground_truths, evaluator


def build_bootstrap_state(saved, ground_truths, evaluator, tuning_ids):
    """Build the same per-image score/TP/FP state expected by the shared bootstrap."""
    scores, labels, offsets, gt_counts = [], [], [0], []
    for image_index, image_id in enumerate(tuning_ids):
        key = str(image_id)
        detections = saved[key]
        gt_boxes = ground_truths[key]
        gt_counts.append(len(gt_boxes))
        matched = np.zeros(len(gt_boxes), dtype=bool)
        per_image_labels = np.zeros(len(detections), dtype=np.uint8)
        # Python's stable descending sort matches the evaluator's confidence sort.
        order = sorted(
            range(len(detections)),
            key=lambda i: detections[i]["confidence"],
            reverse=True,
        )
        for detection_index in order:
            det = detections[detection_index]
            if len(gt_boxes) == 0:
                continue
            overlaps = np.asarray([
                evaluator.calculate_iou(det["bbox"], gt_box)
                for gt_box in gt_boxes
            ])
            best_index = int(np.argmax(overlaps))
            if overlaps[best_index] >= evaluator.IOU_THRESHOLD and not matched[best_index]:
                per_image_labels[detection_index] = 1
                matched[best_index] = True
        scores.extend(float(item["confidence"]) for item in detections)
        labels.extend(per_image_labels.tolist())
        offsets.append(len(scores))

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.uint8)
    offsets = np.asarray(offsets, dtype=np.int64)
    gt_counts = np.asarray(gt_counts, dtype=np.int64)
    image_index = np.repeat(np.arange(len(tuning_ids), dtype=np.int16), np.diff(offsets))
    order = np.argsort(-scores, kind="stable")
    return {
        "scores_original": scores,
        "labels_original": labels,
        "offsets": offsets,
        "ground_truth_counts": gt_counts,
        "image_index_original": image_index,
        "scores_sorted": scores[order],
        "labels_sorted": labels[order],
        "image_index_sorted": image_index[order],
    }


def load_shared_bootstrap():
    if not BOOTSTRAP_SOURCE.exists():
        raise FileNotFoundError(f"Shared bootstrap implementation not found: {BOOTSTRAP_SOURCE}")
    namespace = {"__name__": "shared_project_bootstrap", "__file__": str(BOOTSTRAP_SOURCE)}
    exec(compile(BOOTSTRAP_SOURCE.read_text(encoding="utf-8"), str(BOOTSTRAP_SOURCE), "exec"), namespace)
    namespace["N_IMAGES"] = EXPECTED_TUNING_IDS
    namespace["CHUNK_SIZE"] = BOOTSTRAP_CHUNK
    return namespace


def comparison_specs():
    specs = []
    # Each NLM pipeline minus Raw at each strength.
    for h in STRENGTHS:
        for pipeline in PIPELINES:
            specs.append((f"{pipeline}_h{h} - Raw", f"{pipeline}_h{h}", "Raw"))
    # Processing order comparisons at each strength.
    for h in STRENGTHS:
        specs.append((f"Gamma_NLM_h{h} - NLM_Gamma_h{h}", f"Gamma_NLM_h{h}", f"NLM_Gamma_h{h}"))
    # NLM h=3 and h=5 against h=10.
    specs.extend([
        ("NLM_h3 - NLM_h10", "NLM_h3", "NLM_h10"),
        ("NLM_h5 - NLM_h10", "NLM_h5", "NLM_h10"),
    ])
    # Gamma_NLM strengths against the one shared Gamma reference.
    for h in STRENGTHS:
        specs.append((f"Gamma_NLM_h{h} - Gamma", f"Gamma_NLM_h{h}", "Gamma"))
    return specs


def compare_row(detector, name, left, right, point_aps, distributions):
    point = (point_aps[left] - point_aps[right]) * 100.0
    diffs = (distributions[left] - distributions[right]) * 100.0
    se = float(np.std(diffs, ddof=1))
    low, high = map(float, np.percentile(diffs, [2.5, 97.5]))
    excludes_zero = low > 0.0 or high < 0.0
    inside_pm1 = low >= -1.0 and high <= 1.0
    label = "excludes zero" if excludes_zero else (
        "inside +/-1" if inside_pm1 else "inconclusive"
    )
    if np.sign(point) != np.sign(point_aps[left] - point_aps[right]):
        raise AssertionError(f"Point-estimate sign check failed: {name}")
    return {
        "detector": detector,
        "comparison": name,
        "label_family": "sensitivity analysis, exploratory",
        "estimate_pp": float(point),
        "bootstrap_se_pp": se,
        "ci_low_pp": low,
        "ci_high_pp": high,
        "excludes_zero": bool(excludes_zero),
        "inside_pm1": bool(inside_pm1),
        "label": label,
    }


def save_figure(detector, ap_rows):
    rows = [row for row in ap_rows if row["detector"] == detector]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for pipeline in PIPELINES:
        line = [next(r for r in rows if r["pipeline"] == pipeline and r["h"] == h)
                for h in STRENGTHS]
        ax.plot(STRENGTHS, [r["ap50_percent"] for r in line], marker="o", label=pipeline)
    raw = next(r for r in rows if r["pipeline"] == "Raw")
    gamma = next(r for r in rows if r["pipeline"] == "Gamma")
    ax.axhline(raw["ap50_percent"], linestyle="--", color="black", label="Raw reference")
    ax.axhline(gamma["ap50_percent"], linestyle=":", color="gray", label="Gamma reference")
    ax.set_xticks(STRENGTHS)
    ax.set_xlabel("NLM strength (h = hColor)")
    ax.set_ylabel("AP@0.5 (%)")
    ax.set_title(f"{detector}: tuning split NLM strength sensitivity")
    ax.grid(alpha=0.25)
    ax.legend()
    filename = "retinaface_nlm_sensitivity.png" if detector == DETECTORS[0] else "yunet_nlm_sensitivity.png"
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


def write_readme(started_at, finished_at, runtime_seconds, tuning_ids,
                 ap_rows, comparison_rows, nlm_runtime, max_brute_diff):
    versions = {
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }
    lines = [
        "NLM Strength Sensitivity (TUNING split only)", "",
        f"- Started: {started_at}", f"- Finished / experiments frozen: {finished_at}",
        f"- Stop deadline set before execution: {STOP_DEADLINE.isoformat()}.",
        f"- Runtime: {runtime_seconds / 60.0:.2f} minutes.",
        "- Evaluation freeze: no additional detector or bootstrap experiment runs after this analysis completed.",
        f"- IDs: saved seed-42 tuning split ({len(tuning_ids)} images). The tuning/evaluation overlap assertion against the first 500 evaluation IDs passed with zero overlaps.",
        "- Only evaluation_ids.json was read for the overlap assertion; no 500-image predictions, metrics, or bootstrap outputs were accessed. This report does not compare h=10 values with the 500-image evaluation results.",
        "",
        "Settings",
        "- NLM: cv2.fastNlMeansDenoisingColored, h = hColor in {3, 5, 10}, template window 7, search window 21.",
        "- Gamma: 1.5. Pipelines at each NLM strength: NLM, Gamma_NLM, NLM_Gamma; Raw and Gamma were each run once per detector.",
        "- Detectors: RetinaFace ResNet50 and YuNet, CPU only.",
        f"- RetinaFace: confidence={RETINAFACE_CONFIDENCE_THRESHOLD}, top-K={RETINAFACE_TOP_K}, NMS={RETINAFACE_NMS_THRESHOLD}, keep-top-K={RETINAFACE_KEEP_TOP_K}; PyTorch threads={torch.get_num_threads()}.",
        f"- YuNet: confidence={YUNET_CONFIDENCE_THRESHOLD}, NMS={YUNET_NMS_THRESHOLD}, top-K={YUNET_TOP_K}, CPU target; OpenCV threads={cv2.getNumThreads()}.",
        "- AP@0.5 was calculated with evaluate_retinaface.py and evaluate_yunet.py (greedy one-to-one matching at IoU 0.5; all-points precision-envelope AP).",
        f"- Paired weighted bootstrap reused outputs/bootstrap/run_bootstrap.py: {N_RESAMPLES} resamples, seed {SEED}, 100 images/resample; the same resample counts were shared across all 22 conditions.",
        "- Comparisons are labelled sensitivity analysis, exploratory. No p-values were computed.",
        "",
        "Checks",
        f"- Unit weights reproduced full-sample AP for all {len(ap_rows)} detector-condition rows within 1e-12.",
        f"- Explicit expanded-list bootstrap matched the weighted method on 10 resamples for all {len(ap_rows)} rows; maximum AP difference {max_brute_diff:.3g}.",
        "- Fixed-seed resampling reproduced identical draw indices and multiplicity counts.",
        f"- Median direct NLM runtime per image: h=3 {nlm_runtime[3]:.3f} ms; h=5 {nlm_runtime[5]:.3f} ms; h=10 {nlm_runtime[10]:.3f} ms.",
        "",
        "Software",
        "- " + "; ".join(f"{name} {version}" for name, version in versions.items()),
        "",
        "Prediction JSON files use the project's image-ID-to-detections format and are stored beside these reports.",
    ]
    (OUT / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    started_wall = now_local()
    if started_wall >= STOP_DEADLINE:
        raise TimeoutError(f"Start time is past the fixed cutoff {STOP_DEADLINE.isoformat()}.")
    existing_outputs = [path.name for path in OUT.iterdir()
                        if path.name != Path(__file__).name]
    if existing_outputs:
        raise FileExistsError(f"Output folder already contains outputs; refusing to overwrite: {existing_outputs}")
    started_at = started_wall.isoformat(timespec="seconds")
    tuning_ids, evaluation_head = read_ids_and_assert_disjoint()
    cv2.setNumThreads(10)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    cudnn.benchmark = False
    if torch.get_num_threads() != 4:
        raise RuntimeError("PyTorch did not apply the requested CPU thread setting.")
    if cv2.getNumThreads() != 10:
        raise RuntimeError("OpenCV default thread count differs from the recorded project setting of 10.")

    specs = condition_specs()
    print(f"Disjoint tuning split confirmed: {len(tuning_ids)} tuning IDs, zero overlap with first 500 evaluation IDs.", flush=True)
    raw_images = load_images(tuning_ids)

    # Process each image/condition once and share the resulting array between detectors.
    processed = {spec["key"]: {} for spec in specs}
    nlm_runtime = {h: [] for h in STRENGTHS}
    preprocess_started = time.perf_counter()
    for index, image_id in enumerate(tuning_ids, start=1):
        check_stop_time()
        image = raw_images[image_id]
        for spec in specs:
            output, nlm_ms = make_processed_image(image, spec["pipeline"], spec["h"])
            processed[spec["key"]][image_id] = output
            if spec["pipeline"] == "NLM":
                nlm_runtime[spec["h"]].append(nlm_ms)
        if index % 10 == 0:
            print(f"Prepared sensitivity inputs: {index}/{len(tuning_ids)} images.", flush=True)
    preprocess_seconds = time.perf_counter() - preprocess_started

    models = {
        DETECTORS[0]: make_retinaface(),
        DETECTORS[1]: make_yunet(),
    }
    prediction_paths = {}
    detector_started = time.perf_counter()
    for detector_name, detector in models.items():
        for spec in specs:
            check_stop_time()
            key = spec["key"]
            all_predictions = {}
            for index, image_id in enumerate(tuning_ids, start=1):
                check_stop_time()
                image = processed[key][image_id]
                if detector_name == DETECTORS[0]:
                    predictions, _, _, _ = retina_collector.predict(detector, image)
                else:
                    predictions = predict_yunet(detector, image)
                all_predictions[str(image_id)] = predictions
                if index % 25 == 0:
                    print(f"{detector_name}/{key}: {index}/{len(tuning_ids)}", flush=True)
            path = save_predictions(detector_name, key, all_predictions)
            prediction_paths[(detector_name, key)] = path
            print(f"Saved {path.name}", flush=True)
    detector_seconds = time.perf_counter() - detector_started

    # Load the project's weighted bootstrap code without running its evaluation entry point.
    bootstrap = load_shared_bootstrap()
    draws, counts = bootstrap["make_resamples"](SEED, N_RESAMPLES)
    replay_draws, replay_counts = bootstrap["make_resamples"](SEED, N_RESAMPLES)
    if not np.array_equal(draws, replay_draws) or not np.array_equal(counts, replay_counts):
        raise AssertionError("Seed-42 bootstrap resamples were not reproducible.")

    ap_rows = []
    full_aps = {}
    distributions = {}
    max_brute_diff = 0.0
    evaluation_started = time.perf_counter()
    for detector_name in DETECTORS:
        evaluator = retina_evaluator if detector_name == DETECTORS[0] else yunet_evaluator
        for spec in specs:
            check_stop_time()
            key = spec["key"]
            full_ap, total_gt, saved, gt, evaluator = evaluate_saved_predictions(
                detector_name, prediction_paths[(detector_name, key)], tuning_ids
            )
            state = build_bootstrap_state(saved, gt, evaluator, tuning_ids)
            unit_ap = float(bootstrap["weighted_ap"](
                state, np.ones((1, len(tuning_ids)), dtype=np.int16)
            )[0])
            if not np.isclose(unit_ap, full_ap, rtol=0.0, atol=1e-12):
                raise AssertionError(f"Unit-weight AP mismatch for {detector_name}/{key}: {unit_ap} vs {full_ap}")
            samples = bootstrap["weighted_ap"](state, counts)
            cond_key = (detector_name, key)
            full_aps[cond_key] = full_ap
            distributions[cond_key] = samples
            ap_rows.append({
                "detector": detector_name,
                "condition": key,
                "pipeline": spec["pipeline"],
                "h": spec["h"],
                "hColor": spec["h"],
                "images": len(tuning_ids),
                "ground_truth_faces": total_gt,
                "ap50": full_ap,
                "ap50_percent": full_ap * 100.0,
                "bootstrap_se_pp": float(np.std(samples * 100.0, ddof=1)),
                "ci_low_percent": float(np.percentile(samples * 100.0, 2.5)),
                "ci_high_percent": float(np.percentile(samples * 100.0, 97.5)),
            })
            print(f"Evaluated/bootstrap: {detector_name}/{key} AP={full_ap:.6f}", flush=True)

            for b in range(10):
                check_stop_time()
                brute = bootstrap["explicit_ap_for_resample"](state, draws[b])
                diff = abs(brute - samples[b])
                if diff > 1e-12:
                    raise AssertionError(
                        f"Brute-force mismatch for {detector_name}/{key}, resample {b}: {brute} vs {samples[b]}"
                    )
                max_brute_diff = max(max_brute_diff, diff)
            del saved, gt, state

    evaluation_seconds = time.perf_counter() - evaluation_started
    comparison_rows = []
    ap_lookup = {f"{detector}:{key}": value for (detector, key), value in full_aps.items()}
    distribution_lookup = {f"{detector}:{key}": value for (detector, key), value in distributions.items()}
    for detector_name in DETECTORS:
        for name, left, right in comparison_specs():
            comparison_rows.append(compare_row(
                detector_name, name, f"{detector_name}:{left}", f"{detector_name}:{right}",
                ap_lookup, distribution_lookup,
            ))

    pd.DataFrame(ap_rows).to_csv(OUT / "nlm_sensitivity_ap.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(OUT / "nlm_sensitivity_comparisons.csv", index=False)
    # Preserve all paired draws and condition AP distributions for later re-analysis.
    np.savez_compressed(
        OUT / "nlm_sensitivity_bootstrap_distributions.npz",
        tuning_ids=np.asarray(tuning_ids, dtype="U16"),
        resample_indices=draws,
        resample_counts=counts,
        condition_keys=np.asarray([f"{d}:{s['key']}" for d in DETECTORS for s in specs], dtype="U64"),
        bootstrap_ap=np.asarray([distributions[(d, s["key"])] for d in DETECTORS for s in specs]),
        seed=np.asarray([SEED], dtype=np.int64),
    )
    for detector_name in DETECTORS:
        save_figure(detector_name, ap_rows)

    manifest = {
        "split": "tuning",
        "tuning_ids": tuning_ids,
        "first_500_evaluation_ids_checked": evaluation_head,
        "overlap_count": 0,
        "conditions": specs,
        "prediction_files": {
            f"{detector}:{condition}": path.name
            for (detector, condition), path in prediction_paths.items()
        },
        "detector_parameters": {
            "retinaface": {
                "confidence_threshold": RETINAFACE_CONFIDENCE_THRESHOLD,
                "top_k": RETINAFACE_TOP_K,
                "nms_threshold": RETINAFACE_NMS_THRESHOLD,
                "keep_top_k": RETINAFACE_KEEP_TOP_K,
                "device": "cpu",
            },
            "yunet": {
                "confidence_threshold": YUNET_CONFIDENCE_THRESHOLD,
                "nms_threshold": YUNET_NMS_THRESHOLD,
                "top_k": YUNET_TOP_K,
                "device": "cpu",
            },
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    check_stop_time()
    runtime_seconds = (now_local() - started_wall).total_seconds()
    finished_at = now_local().isoformat(timespec="seconds")
    nlm_medians = {h: float(np.median(values)) for h, values in nlm_runtime.items()}
    write_readme(
        started_at, finished_at, runtime_seconds, tuning_ids, ap_rows,
        comparison_rows, nlm_medians, max_brute_diff,
    )
    print(
        f"Completed tuning-only NLM sensitivity analysis in {runtime_seconds / 60.0:.2f} minutes; "
        f"bootstrap checks passed for {len(ap_rows)} condition rows.",
        flush=True,
    )


if __name__ == "__main__":
    main()
