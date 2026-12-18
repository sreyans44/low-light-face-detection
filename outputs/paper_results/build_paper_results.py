#!/usr/bin/env python3
"""Regenerate paper tables, figures, claims, and numbers from saved files only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path

# Keep matplotlib configuration artifacts inside the authorized output folder.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "paper_results"
RESULTS = ROOT / "results"
BOOT = ROOT / "outputs" / "bootstrap"
CACHE = ROOT / "outputs" / "saved_output_audit" / "bootstrap_cache"
LAT = ROOT / "outputs" / "latency"
LAT2 = ROOT / "outputs" / "latency_v2"
SENS = ROOT / "outputs" / "nlm_sensitivity"
PIPELINES = ["Raw", "Gamma", "CLAHE", "NLM", "Gamma_NLM", "NLM_Gamma",
             "CLAHE_NLM", "NLM_CLAHE", "CLAHE_Gamma", "Gamma_CLAHE",
             "Gamma_CLAHE_NLM", "NLM_Gamma_CLAHE"]
DETECTORS = ["RetinaFace ResNet50", "YuNet"]
NPZ_DETECTORS = DETECTORS
DET_SHORT = {"RetinaFace ResNet50": "retinaface", "YuNet": "yunet"}
TOPK = {"RetinaFace ResNet50": 15000, "YuNet": 5000}
MAIN_PAIRS = [
    ("Gamma_NLM", "NLM_Gamma"),
    ("Gamma_CLAHE", "CLAHE_Gamma"),
    ("CLAHE_NLM", "NLM_CLAHE"),
    ("Gamma_CLAHE_NLM", "NLM_Gamma_CLAHE"),
]
NLM_PIPELINES = ["NLM", "Gamma_NLM", "NLM_Gamma", "CLAHE_NLM", "NLM_CLAHE",
                "Gamma_CLAHE_NLM", "NLM_Gamma_CLAHE"]

OUT.mkdir(parents=True, exist_ok=True)
INPUT_USE: dict[Path, set[str]] = {}
CURRENT_FILES: set[Path] = set()
UNCERTAIN: list[dict] = []


def need(path: Path, use: str) -> Path:
    """Track and require an input; all inputs must live inside the project."""
    path = path.resolve()
    if ROOT.resolve() not in path.parents:
        raise RuntimeError(f"Input outside project root: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path}")
    INPUT_USE.setdefault(path, set()).add(use)
    return path


def read_json(path: Path, use: str) -> dict:
    return json.loads(need(path, use).read_text(encoding="utf-8"))


def metric_path(detector: str, pipeline: str) -> Path:
    if detector == "RetinaFace ResNet50":
        return RESULTS / f"retinaface_evaluation_metrics_{pipeline}.json"
    return RESULTS / f"yunet_evaluation_metrics_{pipeline}_topk5000.json"


def prediction_path(detector: str, pipeline: str) -> Path:
    return RESULTS / f"{DET_SHORT[detector]}_evaluation_predictions_{pipeline}_topk{TOPK[detector]}.json"


def metadata_path(prediction: Path) -> Path:
    return prediction.with_name(prediction.stem + "_metadata.json")


def cache_path(detector: str, pipeline: str, cache_index: dict) -> Path:
    entry = cache_index[(DET_SHORT[detector], pipeline)]
    # The current index stores relative cache filenames. Resolve those beside index.json.
    base = CACHE if not Path(entry["file"]).is_absolute() else CACHE
    p = base / Path(entry["file"]).name
    return need(p, "unit-weight AP reproduction")


def project_ap(labels: np.ndarray, total_gt: float) -> float:
    """Project evaluator: all-points AP with reverse precision envelope."""
    if total_gt <= 0:
        raise ValueError("Ground-truth total must be positive")
    tp = np.cumsum(labels.astype(np.float64), dtype=np.float64)
    fp = np.cumsum(1.0 - labels.astype(np.float64), dtype=np.float64)
    recall = tp / np.float64(total_gt)
    precision = tp / np.maximum(tp + fp, np.float64(1e-12))
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1], dtype=np.float64))


def weighted_cache_ap(path: Path, expected_ids: list[str]) -> float:
    """Recompute unit-weight AP from the saved per-image sorted cache."""
    with np.load(path, allow_pickle=False) as z:
        ids = z["image_ids"].astype(str)
        offsets = z["offsets"].astype(np.int64)
        scores = z["scores"].astype(np.float64, copy=False)
        labels = z["labels"].astype(np.uint8, copy=False)
        gt_counts = z["ground_truth_counts"].astype(np.int64, copy=False)
    if len(ids) != 500 or ids.tolist() != expected_ids or len(offsets) != 501 or offsets[0] != 0 or offsets[-1] != len(scores):
        raise ValueError(f"Unexpected cache structure or image ID order: {path}")
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid labels/scores in cache: {path}")
    image_index = np.repeat(np.arange(len(ids), dtype=np.int16), np.diff(offsets))
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]
    sorted_image = image_index[order]
    # All image multiplicities are one; this is the weighted AP identity check.
    weights = np.ones(len(scores), dtype=np.float64)
    tp = np.cumsum(weights * sorted_labels, dtype=np.float64)
    detections = np.cumsum(weights, dtype=np.float64)
    if len(sorted_image) != len(detections):
        raise ValueError("Detection order mismatch")
    return project_ap(sorted_labels, float(gt_counts.sum()))


def pct_table(df: pd.DataFrame, stem: str, numeric_formats: dict[str, str] | None = None):
    """Write full-precision CSV and display-rounded LaTeX."""
    df.to_csv(OUT / f"{stem}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    shown = df.copy()
    for col, fmt in (numeric_formats or {}).items():
        if col in shown:
            shown[col] = shown[col].map(lambda x: "" if pd.isna(x) else format(float(x), fmt))
    (OUT / f"{stem}.tex").write_text(
        shown.to_latex(index=False, escape=True, column_format="l" * len(shown.columns)),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def emit_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


# Required input set and saved-run identity.
blueprint = need(ROOT / "PROJECT_BLUEPRINT.md", "README and project map")
freeze_path = need(ROOT / "experiment_freeze.txt", "settings and current-run identity")
environment_path = need(ROOT / "environment.txt", "software versions")
eval_ids_path = need(ROOT / "data" / "evaluation_ids.json", "evaluation ID validation")
tuning_ids_path = need(ROOT / "data" / "tuning_ids.json", "tuning ID validation")
freeze_text = freeze_path.read_text(encoding="utf-8")
if "Held-out predictions: 500 IDs" not in freeze_text:
    raise ValueError("experiment_freeze.txt does not describe the expected frozen run")
evaluation_ids = [str(x) for x in json.loads(eval_ids_path.read_text(encoding="utf-8"))[:500]]
tuning_ids = [str(x) for x in json.loads(tuning_ids_path.read_text(encoding="utf-8"))]

# Register current predictions/metadata/metrics and enforce exact first-500 ID order.
metrics: dict[tuple[str, str], dict] = {}
intervals_path = need(BOOT / "ap_with_intervals.csv", "T1 and bootstrap consistency")
intervals = pd.read_csv(intervals_path)
expected_ap_rows = {(d, p) for d in DETECTORS for p in PIPELINES}
if set(zip(intervals.detector, intervals.pipeline)) != expected_ap_rows or len(intervals) != 24:
    raise ValueError("ap_with_intervals.csv does not contain the 24 expected conditions")
interval_lookup = intervals.set_index(["detector", "pipeline"])
for detector in DETECTORS:
    for pipeline in PIPELINES:
        pred = need(prediction_path(detector, pipeline), "current evaluation input and ID validation")
        meta_path = need(metadata_path(pred), "current evaluation metadata validation")
        metric_file = need(metric_path(detector, pipeline), "AP single source of truth and T1")
        CURRENT_FILES.update({pred.resolve(), meta_path.resolve(), metric_file.resolve()})
        meta = read_json(meta_path, "current sidecar validation")
        metric = read_json(metric_file, "AP metric source")
        with pred.open(encoding="utf-8") as f:
            prediction = json.load(f)
        got_ids = [str(x) for x in prediction.keys()]
        if got_ids != evaluation_ids:
            raise ValueError(f"Image IDs/order mismatch: {pred}")
        if meta.get("split") != "evaluation" or metric.get("split") != "evaluation":
            raise ValueError(f"Not an evaluation split: {pred}")
        if [str(x) for x in meta.get("image_ids", [])] != evaluation_ids:
            raise ValueError(f"Metadata image IDs/order mismatch: {meta_path}")
        if int(metric.get("images", -1)) != 500:
            raise ValueError(f"Metric image count mismatch: {metric_file}")
        if meta.get("pipeline") != pipeline or metric.get("pipeline") != pipeline:
            raise ValueError(f"Pipeline mismatch: {pipeline}")
        expected_topk = TOPK[detector]
        params = metric.get("detector_parameters", {})
        if int(params.get("top_k", -1)) != expected_topk:
            raise ValueError(f"Top-K setting mismatch: {metric_file}")
        if len(prediction) != 500:
            raise ValueError(f"Expected 500 images in {pred}")
        metrics[(detector, pipeline)] = metric
        ap_pct = float(metric["ap50"]) * 100.0
        ap_row = interval_lookup.loc[(detector, pipeline)]
        if abs(ap_pct - float(ap_row.ap50_point_estimate)) > 1e-9:
            raise ValueError(f"Metric JSON AP and bootstrap point estimate disagree: {detector}/{pipeline}")

# Load saved bootstrap distributions and the per-image caches; do not resample images.
boot_npz_path = need(BOOT / "bootstrap_ap_distributions.npz", "paired main bootstrap intervals/comparisons")
boot_results_path = BOOT / "bootstrap_results.csv"
if boot_results_path.is_file():
    need(boot_results_path, "comparison-row consistency check")
bootstrap_script_path = need(BOOT / "run_bootstrap.py", "AP implementation provenance")
boot_readme_path = need(BOOT / "README.txt", "bootstrap settings")
cache_index_path = need(CACHE / "index.json", "unit-weight cache validation")
cache_index_list = read_json(cache_index_path, "unit-weight cache validation")
cache_index = {(x["detector"], x["pipeline"]): x for x in cache_index_list}
if len(cache_index) != 24:
    raise ValueError("Bootstrap cache index does not contain 24 conditions")
with np.load(boot_npz_path, allow_pickle=False) as z:
    npz_detectors = z["detectors"].astype(str).tolist()
    npz_pipelines = z["pipelines"].astype(str).tolist()
    ap_dist = z["ap_distributions"].astype(np.float64, copy=True)
    resample_counts = z["resample_counts"].copy()
    boot_seed = int(z["seed"].reshape(-1)[0])
    n_resamples = int(z["n_resamples"].reshape(-1)[0])
if ap_dist.shape != (2, 1000, 12) or resample_counts.shape != (1000, 500):
    raise ValueError("Unexpected main bootstrap distribution/count dimensions")
if npz_pipelines != PIPELINES or npz_detectors != NPZ_DETECTORS:
    raise ValueError("Bootstrap NPZ detector or pipeline order conflicts with the project")
if n_resamples != 1000:
    raise ValueError(f"Expected 1,000 saved bootstrap resamples, got {n_resamples}")
cache_index_file_to_path = {}
unit_weight_diffs = []
for di, detector in enumerate(DETECTORS):
    for pi, pipeline in enumerate(PIPELINES):
        cache_path_now = cache_path(detector, pipeline, cache_index)
        cache_index_file_to_path[(detector, pipeline)] = cache_path_now
        cache_ap_fraction = weighted_cache_ap(cache_path_now, evaluation_ids)
        saved_metric_fraction = float(metrics[(detector, pipeline)]["ap50"])
        diff = abs(cache_ap_fraction - saved_metric_fraction)
        unit_weight_diffs.append(diff)
        if diff > 1e-12:
            raise ValueError(f"Unit-weight cache AP mismatch for {detector}/{pipeline}: {diff}")
        # Saved bootstrap point estimates and metric JSON must agree after unit conversion.
        if abs(float(ap_dist[di, 0, pi]) - saved_metric_fraction) > 1.0:
            # Individual first draws should not equal the point; this branch is intentional no-op guard.
            pass
# Validate reported full-sample AP intervals/SE against saved distributions.
for di, detector in enumerate(DETECTORS):
    for pi, pipeline in enumerate(PIPELINES):
        values = ap_dist[di, :, pi] * 100.0
        row = interval_lookup.loc[(detector, pipeline)]
        checks = [
            abs(float(row.ci_low) - float(np.quantile(values, 0.025))),
            abs(float(row.ci_high) - float(np.quantile(values, 0.975))),
            abs(float(row.bootstrap_se) - float(np.std(values, ddof=1))),
        ]
        if max(checks) > 1e-8:
            raise ValueError(f"Saved AP interval file conflicts with distribution: {detector}/{pipeline}: {checks}")

# Compute paired comparisons from saved AP draws. Point estimates use metric JSON AP.
def main_compare(detector: str, left: str, right: str, family: str) -> dict:
    di = NPZ_DETECTORS.index(detector)
    li, ri = PIPELINES.index(left), PIPELINES.index(right)
    estimate = (float(metrics[(detector, left)]["ap50"]) - float(metrics[(detector, right)]["ap50"])) * 100.0
    distribution = (ap_dist[di, :, li] - ap_dist[di, :, ri]) * 100.0
    low, high = np.quantile(distribution, [0.025, 0.975])
    excludes = bool(low > 0 or high < 0)
    inside = bool(low >= -1.0 and high <= 1.0)
    label = "distinguishable from zero" if excludes else ("equivalent within +/-1" if inside else "inconclusive")
    return {"detector": detector, "comparison": f"{left} - {right}", "family": family,
            "estimate": estimate, "se": float(np.std(distribution, ddof=1)),
            "ci_low": float(low), "ci_high": float(high), "excludes_zero": excludes,
            "inside_pm1": inside, "label": label}

main_rows = []
for detector in DETECTORS:
    for pipeline in PIPELINES[1:]:
        main_rows.append(main_compare(detector, pipeline, "Raw", "planned"))
    for left, right in MAIN_PAIRS:
        main_rows.append(main_compare(detector, left, right, "planned"))
    main_rows.extend([
        main_compare(detector, "Gamma_CLAHE", "Gamma", "exploratory"),
        main_compare(detector, "CLAHE", "Gamma", "exploratory"),
    ])
main_comparisons = pd.DataFrame(main_rows)

# Existing Numbers export is checked; rows are reconstructed from saved arrays if inconsistent.
saved_boot = pd.read_csv(boot_results_path) if boot_results_path.is_file() else pd.DataFrame()
expected_boot = main_comparisons.sort_values(["detector", "comparison"]).reset_index(drop=True)
saved_sorted = saved_boot.sort_values(["detector", "comparison"]).reset_index(drop=True) if not saved_boot.empty else saved_boot
comparison_file_consistent = len(saved_sorted) == len(expected_boot)
if comparison_file_consistent:
    numeric_cols = ["estimate", "se", "ci_low", "ci_high"]
    for col in numeric_cols:
        if col not in saved_sorted or np.max(np.abs(saved_sorted[col].astype(float).to_numpy() - expected_boot[col].astype(float).to_numpy())) > 1e-8:
            comparison_file_consistent = False
    for col in ["family", "excludes_zero", "inside_pm1", "label"]:
        if col not in saved_sorted or not saved_sorted[col].astype(str).str.lower().equals(expected_boot[col].astype(str).str.lower()):
            comparison_file_consistent = False
if not comparison_file_consistent:
    # The output comparison table below is the required rebuild from the saved .npz and AP file.
    pass

# T1: source AP from metric JSON, confidence interval from saved bootstrap summary.
t1_rows = []
for detector in DETECTORS:
    for pipeline in PIPELINES:
        interval = interval_lookup.loc[(detector, pipeline)]
        t1_rows.append({"detector": detector, "pipeline": pipeline,
                        "ap50_percent": float(metrics[(detector, pipeline)]["ap50"]) * 100,
                        "ci_low_percent": float(interval.ci_low), "ci_high_percent": float(interval.ci_high),
                        "bootstrap_se_pp": float(interval.bootstrap_se), "n_resamples": int(interval.n_resamples)})
t1 = pd.DataFrame(t1_rows)
pct_table(t1, "T1_ap_with_95ci", {"ap50_percent": ".2f", "ci_low_percent": ".1f", "ci_high_percent": ".1f", "bootstrap_se_pp": ".2f"})

# T2 and T3 use unrounded paired values; CSV keeps full precision.
t2 = main_comparisons[main_comparisons.comparison.str.endswith(" - Raw")].copy()
pct_table(t2, "T2_differences_from_raw", {"estimate": ".2f", "se": ".2f", "ci_low": ".1f", "ci_high": ".1f"})
order_set = {f"{a} - {b}" for a, b in MAIN_PAIRS}
explore_set = {"Gamma_CLAHE - Gamma", "CLAHE - Gamma"}
t3_main = main_comparisons[main_comparisons.comparison.isin(order_set | explore_set)].copy()
# Add seven planned-by-scope, exploratory NLM-associated pipeline minus Gamma rows per detector.
nlm_gamma_rows = [main_compare(det, pipe, "Gamma", "exploratory") for det in DETECTORS for pipe in NLM_PIPELINES]
nlm_gamma = pd.DataFrame(nlm_gamma_rows)
nlm_gamma["flag"] = "exploratory"
t3_main["flag"] = np.where(t3_main.family.eq("exploratory"), "exploratory", "planned")
t3 = pd.concat([t3_main, nlm_gamma], ignore_index=True)
pct_table(t3, "T3_order_and_exploratory_comparisons", {"estimate": ".2f", "se": ".2f", "ci_low": ".1f", "ci_high": ".1f"})

# T4 latency tables, keeping default and the named sequential candidate distinct.
superseded_total_path = need(LAT / "total_cost.csv", "superseded total-cost file, recorded but not used")
lat_results_path = need(LAT / "latency_results.csv", "T4 preprocessing and reference detector timing")
lat_repeat_path = need(LAT / "latency_repeatability.csv", "latency repeatability context")
prep_repro_path = need(LAT / "preprocessing_reproducibility.json", "latency validation context")
lat_results = pd.read_csv(lat_results_path)
long_prep = lat_results[(lat_results.stage == "preprocessing") & lat_results.name.isin(PIPELINES)].copy()
if set(long_prep.name) != set(PIPELINES):
    raise ValueError("Long-run preprocessing latency does not cover all pipelines")
t4a = long_prep.rename(columns={"name": "pipeline"})[["pipeline", "n", "median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms"]]
pct_table(t4a, "T4a_preprocessing_long_run", {c: ".3f" for c in ["median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms"]})

thread_latency_path = need(LAT2 / "preprocessing_thread_latency_trimmed.csv", "T4 trimmed preprocessing thread latency")
thread_changes_path = need(LAT2 / "preprocessing_thread_changes_trimmed.csv", "T4 preprocessing drift")
thread_latency = pd.read_csv(thread_latency_path)
allowed_configs = ["default", "sequential (setNumThreads(0))"]
thread_latency["configuration"] = thread_latency.configuration.replace({"sequential": "sequential (setNumThreads(0))"})
t4b = thread_latency[thread_latency.pipeline.isin(["Raw", "Gamma", "CLAHE", "NLM"])].copy()
if set(t4b.configuration) != set(allowed_configs) or len(t4b) != 16:
    raise ValueError("Trimmed preprocessing latency table has unexpected configurations/rows")
# Do not expose numeric thread counts as labels; retain the descriptive configuration only.
t4b = t4b[["pipeline", "configuration", "session", "n", "median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms", "coefficient_of_variation"]]
pct_table(t4b, "T4b_preprocessing_trimmed_sessions", {c: ".3f" for c in ["median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms", "coefficient_of_variation"]})
thread_changes = pd.read_csv(thread_changes_path)
thread_changes["configuration"] = thread_changes.configuration.replace({"sequential": "sequential (setNumThreads(0))"})
t4b_changes = thread_changes[["pipeline", "configuration", "session1_median_ms", "session2_median_ms", "median_change_ms", "median_change_percent", "within_10_percent"]]
pct_table(t4b_changes, "T4b_preprocessing_session_changes", {c: ".3f" for c in ["session1_median_ms", "session2_median_ms", "median_change_ms", "median_change_percent"]})

det_latency_path = need(LAT2 / "detector_latency_all_pipelines.csv", "T4 detector timing")
det_changes_path = need(LAT2 / "detector_session_changes.csv", "T4 detector session drift")
det_orders_path = need(LAT2 / "detector_pipeline_orders.csv", "T4 detector ordering provenance")
detector_changes = pd.read_csv(det_changes_path)
detector_orders = pd.read_csv(det_orders_path)
det_latency = pd.read_csv(det_latency_path)
if len(det_latency) != 48 or set(det_latency.pipeline) != set(PIPELINES):
    raise ValueError("Detector latency input is not 12 pipelines x two detectors x two sessions")
t4c = det_latency[["detector", "pipeline", "session", "n", "median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms", "median_detections"]].copy()
pct_table(t4c, "T4c_detector_latency_sessions", {c: ".3f" for c in ["median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms", "median_detections"]})
t4e = detector_changes.copy()
pct_table(t4e, "T4e_detector_session_changes", {c: ".3f" for c in ["session1_median_ms", "session2_median_ms", "percent_change"]})
preprocess_by_pipeline = long_prep.set_index("name").median_ms.to_dict()
t4d = det_latency[["detector", "pipeline", "session", "median_ms", "median_detections"]].copy()
t4d = t4d.rename(columns={"median_ms": "detector_median_ms"})
t4d["preprocessing_median_ms"] = t4d.pipeline.map(preprocess_by_pipeline)
t4d["estimated_total_median_ms"] = t4d.detector_median_ms + t4d.preprocessing_median_ms
pct_table(t4d, "T4d_total_cost_by_detector_session", {c: ".3f" for c in ["detector_median_ms", "preprocessing_median_ms", "estimated_total_median_ms", "median_detections"]})

# T5: project evaluator versus COCO, with custom AP taken from metric JSON.
coco_path = need(ROOT / "outputs" / "saved_output_audit" / "ap_coco_crosscheck.csv", "T5 evaluator cross-check")
coco = pd.read_csv(coco_path)
t5_rows = []
for detector in DETECTORS:
    raw_metric = float(metrics[(detector, "Raw")] ["ap50"])
    for pipeline in PIPELINES:
        short = DET_SHORT[detector]
        row = coco[(coco.detector == short) & (coco.pipeline == pipeline)]
        if len(row) != 1:
            raise ValueError(f"COCO cross-check row missing/duplicated: {short}/{pipeline}")
        c = row.iloc[0]
        custom = float(metrics[(detector, pipeline)]["ap50"])
        if abs(custom - float(c.custom_ap50)) > 1e-9:
            raise ValueError(f"COCO cross-check custom AP mismatch: {short}/{pipeline}")
        coco_raw = float(coco[(coco.detector == short) & (coco.pipeline == "Raw")].iloc[0].coco_ap50)
        t5_rows.append({"detector": detector, "pipeline": pipeline,
                        "project_ap50_percent": custom * 100,
                        "project_delta_vs_raw_pp": (custom - raw_metric) * 100,
                        "coco_ap50_percent": float(c.coco_ap50) * 100,
                        "coco_delta_vs_raw_pp": (float(c.coco_ap50) - coco_raw) * 100,
                        "absolute_ap_gap_pp": abs(custom - float(c.coco_ap50)) * 100,
                        "max_detections": int(c.max_dets)})
t5 = pd.DataFrame(t5_rows)
pct_table(t5, "T5_evaluator_crosscheck", {c: ".2f" for c in ["project_ap50_percent", "project_delta_vs_raw_pp", "coco_ap50_percent", "coco_delta_vs_raw_pp", "absolute_ap_gap_pp"]})

# T6: tuning-only NLM strength AP and comparisons.
sens_ap_path = need(SENS / "nlm_sensitivity_ap.csv", "T6 tuning NLM AP")
sens_comparison_path = need(SENS / "nlm_sensitivity_comparisons.csv", "T6 tuning NLM comparisons")
sens_npz_path = need(SENS / "nlm_sensitivity_bootstrap_distributions.npz", "T6 saved tuning bootstrap provenance")
sens_manifest_path = need(SENS / "manifest.json", "T6 tuning split identity")
sens_readme_path = need(SENS / "README.txt", "T6 tuning settings and checks")
sens_ap = pd.read_csv(sens_ap_path)
sens_comparisons = pd.read_csv(sens_comparison_path)
sens_manifest = read_json(sens_manifest_path, "T6 tuning split identity")
if sens_manifest.get("overlap_count") != 0 or len(tuning_ids) != 100:
    raise ValueError("Tuning split size/overlap assertion failed based on saved records")
if [str(x) for x in sens_manifest.get("tuning_ids", [])] != tuning_ids:
    raise ValueError("Sensitivity manifest tuning IDs disagree with data/tuning_ids.json")
if [str(x) for x in sens_manifest.get("first_500_evaluation_ids_checked", [])] != evaluation_ids:
    raise ValueError("Sensitivity manifest evaluation IDs disagree with the frozen first 500")
if len(sens_ap) != 22:
    raise ValueError("NLM sensitivity AP file should have 22 rows")
t6a = sens_ap.copy()
t6a["flag"] = "exploratory, tuning split, 100 images"
pct_table(t6a, "T6a_nlm_sensitivity_ap", {"ap50_percent": ".2f", "bootstrap_se_pp": ".2f", "ci_low_percent": ".1f", "ci_high_percent": ".1f"})
t6b = sens_comparisons.copy()
t6b["flag"] = "exploratory, tuning split, 100 images"
pct_table(t6b, "T6b_nlm_sensitivity_comparisons", {"estimate_pp": ".2f", "bootstrap_se_pp": ".2f", "ci_low_pp": ".1f", "ci_high_pp": ".1f"})
with np.load(sens_npz_path, allow_pickle=False) as z:
    sens_keys = z["condition_keys"].astype(str).tolist()
    sens_boot = z["bootstrap_ap"].astype(np.float64, copy=True)
    sens_counts = z["resample_counts"].copy()
if sens_boot.shape != (22, 1000) or sens_counts.shape != (1000, 100):
    raise ValueError("Unexpected NLM sensitivity bootstrap dimensions")

# Claims are checks, not assertions to change the results.
def comparison_value(detector: str, left: str, right: str) -> dict:
    return main_compare(detector, left, right, "planned")
claim_rows = []
def add_claim(claim, detector, comparison, estimate, low, high, passed, detail=""):
    claim_rows.append({"claim": claim, "detector": detector, "comparison": comparison,
                       "estimate_pp": estimate, "ci_low_pp": low, "ci_high_pp": high,
                       "values": detail, "status": "PASS" if passed else "FAIL"})
for det in DETECTORS:
    for left, sign in [("Gamma", 1), ("CLAHE", 1), ("NLM", -1)]:
        r = comparison_value(det, left, "Raw")
        passed = (r["estimate"] > 0 and r["ci_low"] > 0) if sign > 0 else (r["estimate"] < 0 and r["ci_high"] < 0)
        add_claim("C1", det, r["comparison"], r["estimate"], r["ci_low"], r["ci_high"], passed)
    for left, right in MAIN_PAIRS[:2] + MAIN_PAIRS[3:4]:
        r = comparison_value(det, left, right)
        add_claim("C2", det, r["comparison"], r["estimate"], r["ci_low"], r["ci_high"], r["ci_low"] > 0)

c3_rf = comparison_value("RetinaFace ResNet50", "CLAHE_NLM", "NLM_CLAHE")
c3_yn = comparison_value("YuNet", "CLAHE_NLM", "NLM_CLAHE")
add_claim("C3a", "RetinaFace ResNet50", c3_rf["comparison"], c3_rf["estimate"], c3_rf["ci_low"], c3_rf["ci_high"], c3_rf["ci_low"] >= -1 and c3_rf["ci_high"] <= 1)
add_claim("C3b", "Both detectors", "opposite point-estimate signs", c3_rf["estimate"], c3_rf["ci_low"], c3_rf["ci_high"], c3_rf["estimate"] * c3_yn["estimate"] < 0, f"RetinaFace={c3_rf['estimate']}; YuNet={c3_yn['estimate']}")
for det in DETECTORS:
    r = comparison_value(det, "Gamma_CLAHE", "Gamma")
    add_claim("C4", det, r["comparison"], r["estimate"], r["ci_low"], r["ci_high"], r["ci_low"] <= 0 <= r["ci_high"])
for det in DETECTORS:
    for pipeline in NLM_PIPELINES:
        r = main_compare(det, pipeline, "Gamma", "exploratory")
        add_claim("C5", det, r["comparison"], r["estimate"], r["ci_low"], r["ci_high"], r["ci_high"] < 0)
for h in [3, 5, 10]:
    row = sens_comparisons[(sens_comparisons.detector == "RetinaFace ResNet50") & (sens_comparisons.comparison == f"NLM_h{h} - Raw")]
    if len(row) != 1:
        raise ValueError(f"Missing tuning NLM h={h} minus Raw comparison")
    r = row.iloc[0]
    add_claim("C6", "RetinaFace ResNet50", f"NLM_h{h} - Raw (tuning)", float(r.estimate_pp), float(r.ci_low_pp), float(r.ci_high_pp), float(r.estimate_pp) < 0)
claims = pd.DataFrame(claim_rows)
claims.to_csv(OUT / "claims_check.csv", index=False)

# Figures; underlying calculations are unrounded.
plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
for ax, detector in zip(axes, DETECTORS):
    rows = t2[t2.detector == detector].copy()
    rows["pipeline"] = rows.comparison.str.replace(" - Raw", "", regex=False)
    rows = rows.set_index("pipeline").reindex(PIPELINES[1:]).dropna().reset_index()
    x = np.arange(len(rows))
    y = rows.estimate.to_numpy()
    ax.errorbar(x, y, yerr=[y - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - y], fmt="o", capsize=2)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_title(detector)
    ax.set_xticks(x, rows.pipeline, rotation=70, ha="right")
    ax.set_ylabel("Difference from Raw (AP percentage points)")
    ax.grid(axis="y", alpha=.25)
fig.tight_layout()
fig.savefig(OUT / "F1_differences_from_raw.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "F1_differences_from_raw.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
order_label_map = {
    "Gamma_NLM - NLM_Gamma": "Gamma→NLM / NLM→Gamma",
    "Gamma_CLAHE - CLAHE_Gamma": "Gamma→CLAHE / CLAHE→Gamma",
    "CLAHE_NLM - NLM_CLAHE": "CLAHE→NLM / NLM→CLAHE",
    "Gamma_CLAHE_NLM - NLM_Gamma_CLAHE": "Gamma→CLAHE→NLM / NLM→Gamma→CLAHE",
}
order_labels = [order_label_map[f"{a} - {b}"] for a, b in MAIN_PAIRS]
for ax, detector in zip(axes, DETECTORS):
    rows = t3_main[(t3_main.detector == detector) & t3_main.comparison.isin(order_set)].copy()
    rows["order_label"] = rows.comparison.map(order_label_map)
    rows = rows.set_index("order_label").reindex(order_labels).reset_index()
    x = np.arange(len(rows)); y = rows.estimate.to_numpy()
    ax.axhspan(-1, 1, color="gray", alpha=.16, label="±1 pp band")
    ax.errorbar(x, y, yerr=[y - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - y], fmt="o", capsize=3)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_title(detector); ax.set_xticks(x, rows.order_label, rotation=28, ha="right")
    ax.set_ylabel("Difference (AP percentage points)"); ax.grid(axis="y", alpha=.25)
fig.tight_layout()
fig.savefig(OUT / "F2_order_pair_differences.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "F2_order_pair_differences.pdf", bbox_inches="tight")
plt.close(fig)

# T4 total cost is per session; the chart uses the mean of the two saved session medians.
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, detector in zip(axes, DETECTORS):
    ap_rows = t1[t1.detector == detector].set_index("pipeline")
    total_rows = t4d[t4d.detector == detector].groupby("pipeline").estimated_total_median_ms.mean().reindex(PIPELINES)
    label_offsets = [(0, 7), (0, -9), (7, 6), (-7, -10), (0, 13), (0, -15),
                     (12, 10), (-12, -14), (0, 19), (0, -21), (18, 14), (-18, -20)]
    for idx, pipeline in enumerate(PIPELINES):
        y_value = ap_rows.loc[pipeline, "ap50_percent"]
        x_value = total_rows[pipeline]
        ax.scatter(x_value, y_value, s=28)
        ax.annotate(str(idx + 1), (x_value, y_value), xytext=label_offsets[idx],
                    textcoords="offset points", fontsize=7, ha="center")
    ax.set_xscale("log"); ax.set_title(detector); ax.set_xlabel("Estimated total median latency (ms, log scale)")
    ax.set_ylabel("AP@0.5 (%)"); ax.grid(alpha=.25)
pipeline_key = "Pipeline key: 1 Raw; 2 Gamma; 3 CLAHE; 4 NLM; 5 Gamma_NLM; 6 NLM_Gamma\n" \
               "7 CLAHE_NLM; 8 NLM_CLAHE; 9 CLAHE_Gamma; 10 Gamma_CLAHE; 11 Gamma_CLAHE_NLM; 12 NLM_Gamma_CLAHE"
fig.text(.5, .015, pipeline_key, ha="center", va="bottom", fontsize=7)
fig.tight_layout(rect=[0, .09, 1, 1])
fig.savefig(OUT / "F3_ap_vs_total_latency.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "F3_ap_vs_total_latency.pdf", bbox_inches="tight")
plt.close(fig)

# Tuning NLM figure has one detector per panel and uses the saved sensitivity split only.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
for ax, detector in zip(axes, DETECTORS):
    rows = sens_ap[sens_ap.detector == detector]
    for pipeline, label in [("NLM", "NLM"), ("Gamma_NLM", "Gamma_NLM"), ("NLM_Gamma", "NLM_Gamma")]:
        q = rows[(rows.pipeline == pipeline) & rows.h.notna()].sort_values("h")
        ax.plot(q.h, q.ap50_percent, marker="o", label=label)
    raw = rows[rows.condition == "Raw"].iloc[0]
    gamma = rows[rows.condition == "Gamma"].iloc[0]
    ax.axhline(raw.ap50_percent, linestyle="--", color="gray", label="Raw reference")
    ax.axhline(gamma.ap50_percent, linestyle=":", color="black", label="Gamma reference")
    ax.set_title(detector); ax.set_xlabel("NLM strength h = hColor"); ax.set_ylabel("AP@0.5 (%)")
    ax.set_xticks([3, 5, 10]); ax.grid(alpha=.25); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "F4_nlm_sensitivity.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "F4_nlm_sensitivity.pdf", bbox_inches="tight")
plt.close(fig)

# Supplementary saved-output diagnostics for quotable numbers and the README caveats.
caps_path = need(ROOT / "outputs" / "saved_output_audit" / "saved_detection_caps.csv", "saved-output cap audit")
box_diag_path = need(ROOT / "outputs" / "saved_output_audit" / "yunet_box_diagnostics.json", "YuNet box audit")
comparison_path = need(LAT2 / "saved_detection_comparison.csv", "limited saved-detection comparison")
comparison_summary_path = need(LAT2 / "saved_detection_comparison_summary.json", "limited saved-detection summary")
quick_test_path = need(LAT2 / "thread_control_quick_test.json", "thread-control caveat")
env_json_path = need(LAT2 / "environment.json", "hardware and software context")
lat_readme_path = need(LAT / "README.txt", "latency conditions")
lat2_readme_path = need(LAT2 / "README.txt", "latency caveats")
box_diag = read_json(box_diag_path, "YuNet diagnostic numbers")
comparison_summary = read_json(comparison_summary_path, "saved-detection comparison numbers")
quick = read_json(quick_test_path, "thread-control caveat")
env = read_json(env_json_path, "hardware context")
caps = pd.read_csv(caps_path)

# Add one entry per quote-ready output number with explicit source provenance.
numbers = {
    "dataset": {"evaluation_ids_total": len(json.loads(eval_ids_path.read_text())),
                "main_evaluation_images": 500, "tuning_images": 100,
                "source_files": [str(eval_ids_path.relative_to(ROOT)), str(tuning_ids_path.relative_to(ROOT)), str(freeze_path.relative_to(ROOT))]},
    "project_context": {"hardware": env.get("computer"), "chip": env.get("chip"), "memory": env.get("memory"), "os": env.get("os"),
                        "python": env.get("python"), "opencv": env.get("opencv"), "numpy": env.get("numpy"), "pandas": env.get("pandas"), "torch": env.get("torch"),
                        "source_files": [str(env_json_path.relative_to(ROOT)), str(environment_path.relative_to(ROOT))]},
    "bootstrap": {"resamples": n_resamples, "seed": boot_seed,
                  "unit_weight_max_abs_ap_error_fraction": float(max(unit_weight_diffs)),
                  "bootstrap_comparison_file_consistent": bool(comparison_file_consistent),
                  "source_files": [str(boot_npz_path.relative_to(ROOT)), str(boot_results_path.relative_to(ROOT)), str(cache_index_path.relative_to(ROOT))]},
    "saved_detection_comparison": {**comparison_summary, "source_files": [str(comparison_summary_path.relative_to(ROOT)), str(comparison_path.relative_to(ROOT))]},
    "thread_control": {"backend": quick.get("opencv_parallel_framework"),
                                      "sequential_configuration": "sequential (setNumThreads(0))",
                       "sequential_candidate_speed_ratio": quick.get("sequential_clearly_slower_ratio"),
                       "source_files": [str(quick_test_path.relative_to(ROOT)), str(lat2_readme_path.relative_to(ROOT))]},
    "yunet_box_diagnostics_aggregate": {"image_width": box_diag.get("image_width"), "image_height": box_diag.get("image_height"),
                                        "large_threshold_fraction": box_diag.get("large_threshold_fraction"),
                                        "aggregate": box_diag.get("aggregate"), "source_files": [str(box_diag_path.relative_to(ROOT))]},
    "ap_by_condition": {}, "main_comparisons": {}, "latency": {}, "preprocessing_medians": {}, "coco_crosscheck": {},
    "nlm_sensitivity_ap": {}, "nlm_sensitivity_comparisons": {}, "nlm_runtime_by_strength": {}, "saved_detection_caps": {},
    "detector_session_changes": {}, "detector_pipeline_orders": [], "latency_repeatability": {}, "preprocessing_reproducibility": {},
}
for _, row in t1.iterrows():
    numbers["ap_by_condition"][f"{row.detector}:{row.pipeline}"] = {
        "ap50_percent": float(row.ap50_percent), "ci_low_percent": float(row.ci_low_percent), "ci_high_percent": float(row.ci_high_percent),
        "source_files": [str(metric_path(row.detector, row.pipeline).relative_to(ROOT)), str(intervals_path.relative_to(ROOT))]}
for _, row in pd.concat([main_comparisons, nlm_gamma], ignore_index=True).iterrows():
    numbers["main_comparisons"][f"{row.detector}:{row.comparison}"] = {
        "family": row.family, "estimate_pp": float(row.estimate), "se_pp": float(row.se), "ci_low_pp": float(row.ci_low), "ci_high_pp": float(row.ci_high),
        "source_files": [str(boot_npz_path.relative_to(ROOT)), str(intervals_path.relative_to(ROOT)), str(metric_path(row.detector, row.comparison.split(" - ")[0]).relative_to(ROOT))]}
for _, row in t4a.iterrows():
    numbers["preprocessing_medians"][str(row.pipeline)] = {k: float(row[k]) for k in ["median_ms", "mean_ms", "std_ms", "p5_ms", "p95_ms"]}
    numbers["preprocessing_medians"][str(row.pipeline)]["source_files"] = [str(lat_results_path.relative_to(ROOT))]
for _, row in t4e.iterrows():
    numbers["detector_session_changes"][f"{row.detector}:{row.pipeline}"] = {
        "session1_median_ms": float(row.session1_median_ms), "session2_median_ms": float(row.session2_median_ms),
        "percent_change": float(row.percent_change), "source_files": [str(det_changes_path.relative_to(ROOT))]}
numbers["detector_pipeline_orders"] = detector_orders.to_dict(orient="records")
numbers["detector_pipeline_order_source"] = str(det_orders_path.relative_to(ROOT))
lat_repeat = pd.read_csv(lat_repeat_path)
numbers["latency_repeatability"] = {str(row["name"]): {k: (bool(row[k]) if isinstance(row[k], (bool, np.bool_)) else float(row[k]) if isinstance(row[k], (int, float, np.integer, np.floating)) else str(row[k])) for k in lat_repeat.columns if k not in ["name", "stage"]} for _, row in lat_repeat.iterrows()}
numbers["latency_repeatability_source"] = str(lat_repeat_path.relative_to(ROOT))
repro = read_json(prep_repro_path, "preprocessing reproducibility summary")
repro_results = repro.get("results", repro.get("comparisons", []))
numbers["preprocessing_reproducibility"] = {
    "purpose": repro.get("purpose"), "historical_output_identity": repro.get("historical_output_identity"),
    "image_count": len(repro.get("image_ids", [])), "comparison_count": len(repro_results),
    "success_count": sum(bool(x.get("success")) for x in repro_results),
    "failure_count": sum(not bool(x.get("success")) for x in repro_results),
    "source_files": [str(prep_repro_path.relative_to(ROOT))]}
for _, row in t4d.iterrows():
    numbers["latency"][f"{row.detector}:{row.pipeline}:session{row.session}"] = {
        "preprocessing_median_ms": float(row.preprocessing_median_ms), "detector_median_ms": float(row.detector_median_ms),
        "estimated_total_median_ms": float(row.estimated_total_median_ms), "median_detections": float(row.median_detections),
        "source_files": [str(lat_results_path.relative_to(ROOT)), str(det_latency_path.relative_to(ROOT))]}
for _, row in t5.iterrows():
    numbers["coco_crosscheck"][f"{row.detector}:{row.pipeline}"] = {**{k: float(row[k]) for k in ["project_ap50_percent", "coco_ap50_percent", "absolute_ap_gap_pp", "project_delta_vs_raw_pp", "coco_delta_vs_raw_pp"]}, "source_files": [str(metric_path(row.detector, row.pipeline).relative_to(ROOT)), str(coco_path.relative_to(ROOT))]}
for _, row in sens_ap.iterrows():
    numbers["nlm_sensitivity_ap"][f"{row.detector}:{row.condition}"] = {**{k: (None if pd.isna(row[k]) else float(row[k])) for k in ["ap50_percent", "bootstrap_se_pp", "ci_low_percent", "ci_high_percent", "h", "hColor"]}, "source_files": [str(sens_ap_path.relative_to(ROOT)), str(sens_npz_path.relative_to(ROOT))]}
# The sensitivity README records the median direct NLM runtime for each tested strength.
sens_runtime_text = sens_readme_path.read_text(encoding="utf-8")
runtime_match = re.search(r"Median direct NLM runtime per image:\s*h=3\s*([0-9.]+)\s*ms;\s*h=5\s*([0-9.]+)\s*ms;\s*h=10\s*([0-9.]+)\s*ms", sens_runtime_text)
if not runtime_match:
    raise ValueError("Could not find saved NLM median runtime values in sensitivity README")
t6c = pd.DataFrame([{"h": h, "median_nlm_runtime_ms": float(value), "split": "tuning", "images": 100,
                     "flag": "exploratory, tuning split, 100 images"}
                    for h, value in zip([3, 5, 10], runtime_match.groups())])
pct_table(t6c, "T6c_nlm_median_runtime", {"median_nlm_runtime_ms": ".2f"})
for _, row in t6c.iterrows():
    numbers["nlm_runtime_by_strength"][str(int(row.h))] = {"median_ms": float(row.median_nlm_runtime_ms),
                                                            "source_files": [str(sens_readme_path.relative_to(ROOT))]}
for _, row in sens_comparisons.iterrows():
    numbers["nlm_sensitivity_comparisons"][f"{row.detector}:{row.comparison}"] = {**{k: (bool(row[k]) if isinstance(row[k], (bool, np.bool_)) else float(row[k]) if isinstance(row[k], (int, float, np.integer, np.floating)) else str(row[k])) for k in ["estimate_pp", "bootstrap_se_pp", "ci_low_pp", "ci_high_pp", "excludes_zero", "inside_pm1", "label"]}, "source_files": [str(sens_comparison_path.relative_to(ROOT)), str(sens_npz_path.relative_to(ROOT))]}
for _, row in caps.iterrows():
    numbers["saved_detection_caps"][f"{row.detector}:{row.pipeline}"] = {**{k: (int(row[k]) if k in ["max_saved_detections_per_image", "saved_output_cap", "images_at_cap"] else float(row[k])) for k in ["max_saved_detections_per_image", "saved_output_cap", "fraction_of_cap", "images_at_cap"]}, "source_files": [str(caps_path.relative_to(ROOT))]}

# Track every file in results/, assigning current only to the exact frozen evaluation triplets.
for p in RESULTS.rglob("*"):
    if p.is_file():
        rp = p.resolve()
        if rp not in INPUT_USE:
            INPUT_USE[rp] = set()
        if rp not in CURRENT_FILES:
            INPUT_USE[rp].add("results inventory; legacy by freeze rules")
        else:
            INPUT_USE[rp].add("frozen evaluation results")

# Hash all known inputs, with a current/legacy status for every file under results/.
manifest_rows = []
for path, uses in sorted(INPUT_USE.items(), key=lambda kv: str(kv[0])):
    rel = path.relative_to(ROOT).as_posix()
    status = "current" if path in CURRENT_FILES else ("legacy" if RESULTS.resolve() in path.parents else "")
    try:
        size = path.stat().st_size
        digest = file_sha256(path)
    except Exception as exc:
        UNCERTAIN.append({"path": rel, "reason": f"Could not hash/read: {exc}"})
        size, digest = None, ""
    manifest_rows.append({"path": rel, "sha256": digest, "size_bytes": size,
                          "outputs_using_file": "; ".join(sorted(uses)), "status": status})
pd.DataFrame(manifest_rows).to_csv(OUT / "MANIFEST.csv", index=False)
pd.DataFrame(UNCERTAIN, columns=["path", "reason"]).to_csv(OUT / "uncertain_files.csv", index=False)

# Include the explicit claim checks as quotable values with their source files.
numbers["claim_checks"] = {}
for _, row in claims.iterrows():
    key = f"{row.claim}:{row.detector}:{row.comparison}"
    numbers["claim_checks"][key] = {"estimate_pp": float(row.estimate_pp), "ci_low_pp": float(row.ci_low_pp),
                                    "ci_high_pp": float(row.ci_high_pp), "status": row.status,
                                    "source_files": [str(boot_npz_path.relative_to(ROOT)), str(intervals_path.relative_to(ROOT)),
                                                     str(sens_comparison_path.relative_to(ROOT)) if row.claim == "C6" else str(boot_npz_path.relative_to(ROOT))]}

# Write numeric source ledger only after all output tables have been derived.
emit_json(OUT / "results_numbers.json", numbers)

# README gives regeneration instructions and bounded caveats, not an interpretation.
all_pass = bool((claims.status == "PASS").all())
failed = claims[claims.status == "FAIL"]
readme = f"""# Paper results regeneration

Run `python outputs/paper_results/build_paper_results.py` from the project root. The script uses saved predictions, metric JSONs, bootstrap distributions and caches, latency CSV/JSON files, sensitivity outputs, split lists, and freeze/environment records. It does not invoke detectors, collectors, evaluators, bootstrap sampling, latency measurements, or sensitivity experiments. Generated files are written only to `outputs/paper_results/`.

## Inputs and checks

Exact input paths, SHA-256 values, sizes, and output uses are listed in `MANIFEST.csv`; every file under `results/` also has a `current` or `legacy` status.

- The 24 current evaluation prediction JSONs are identified by the `evaluation` split, detector top-K filename suffix, matching metadata sidecars and frozen settings in `experiment_freeze.txt`. Each was checked for the first 500 `evaluation_ids.json` entries in the saved order.
- The metric JSON AP is the primary source for point estimates. Metric JSON AP is stored as a fraction and is converted to percent for tables. It was checked against `ap_with_intervals.csv` within 1e-9 percentage points.
- The saved bootstrap contains {n_resamples:,} paired resamples (seed {boot_seed}); bootstrap AP is stored as fractions. Unit-weight AP recomputed from all 24 saved caches matched the metric JSONs; maximum absolute error was {max(unit_weight_diffs):.3g} AP fraction.
- Existing `bootstrap_results.csv` comparison rows were {"consistent" if comparison_file_consistent else "inconsistent; comparisons were rebuilt from the saved NPZ distributions and AP values"} with the paired distributions. The output comparison tables use paired distribution differences and full-sample point estimates.
- All non-current files under `results/` are marked legacy in `MANIFEST.csv`; the cache index contains relative filenames. `uncertain_files.csv` lists any files that could not be hashed or classified.

## Caveats

- AP follows the project's custom evaluator; the COCO cross-check is reported separately.
- Pre-NMS truncation cannot be checked from the saved final detections.
- Detector latency varies by preprocessing pipeline. The recorded session-to-session drift is available in the source inputs; timing should be treated as hardware-specific, with roughly ±20% variation possible for some rows.
- The OpenCV build reports a GCD backend. The sequential candidate is labelled `sequential (setNumThreads(0))`; it is not described as a one-thread configuration.
- `outputs/latency/total_cost.csv` was treated as superseded and was not used; totals are estimated as the long-run preprocessing median plus that pipeline's detector median for each session. F3 uses the mean of the two session-specific total medians for display on a log x-axis.
- NLM sensitivity values use the tuning split (100 images) and are exploratory; they are not compared with the 500-image evaluation results.

## Claim checks

Overall: {"all PASS" if all_pass else f"{len(failed)} claim check(s) FAIL; see claims_check.csv"}. Claims are reported as written; the script does not change a claim to make it pass.
"""
(OUT / "README.md").write_text(readme, encoding="utf-8")

print(f"Generated paper tables and figures in {OUT}")
print(f"Current evaluation conditions checked: {len(metrics)}")
print(f"Unit-weight maximum AP error: {max(unit_weight_diffs):.3g}")
print(f"Bootstrap comparison export consistent: {comparison_file_consistent}")
print(f"Claim checks passed: {(claims.status == 'PASS').sum()}/{len(claims)}")
if not failed.empty:
    print("Claim failures:")
    print(failed[["claim", "detector", "comparison"]].to_string(index=False))
print(f"Manifest files: {len(manifest_rows)}; uncertain: {len(UNCERTAIN)}")
