"""Paired, image-level bootstrap CIs for cached DARK FACE AP@0.5."""
from pathlib import Path
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR.parent / "saved_output_audit" / "bootstrap_cache"
PROJECT_RESULTS = Path("/Users/sreyans/lowlight/results")
SEED = 42
N_IMAGES = 500
FIRST_RESAMPLES = 1000
MAX_RESAMPLES = 2000
REASONABLE_SECONDS = 180.0
CHUNK_SIZE = 4

PIPELINES = (
    "Raw", "Gamma", "CLAHE", "NLM", "Gamma_NLM", "NLM_Gamma",
    "CLAHE_NLM", "NLM_CLAHE", "CLAHE_Gamma", "Gamma_CLAHE",
    "Gamma_CLAHE_NLM", "NLM_Gamma_CLAHE",
)
DETECTORS = ("retinaface", "yunet")
DISPLAY = {"retinaface": "RetinaFace ResNet50", "yunet": "YuNet"}

OUTPUT_NAMES = (
    "bootstrap_results.csv",
    "ap_with_intervals.csv",
    "bootstrap_ap_distributions.npz",
    "difference_from_raw.png",
    "order_pair_differences.png",
    "README.txt",
)


def project_ap_from_sorted_labels(labels, total_gt):
    """Project AP: all-points precision envelope, with stable sorted labels."""
    if total_gt <= 0:
        raise ValueError("The resample has no ground-truth faces.")
    tp = np.cumsum(labels, dtype=np.float64)
    fp = np.cumsum(1.0 - labels, dtype=np.float64)
    recall = tp / np.float64(total_gt)
    precision = tp / np.maximum(tp + fp, np.float64(1e-12))

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum(
        (mrec[changes + 1] - mrec[changes]) * mpre[changes + 1],
        dtype=np.float64,
    ))


def load_condition(detector, pipeline, index_by_condition):
    """Load one cache and sort once; stable sort preserves cache order for ties."""
    entry = index_by_condition[(detector, pipeline)]
    cache_path = CACHE_DIR / entry["file"]
    with np.load(cache_path, allow_pickle=False) as cache:
        image_ids = cache["image_ids"].astype(str)
        offsets = cache["offsets"].astype(np.int64)
        scores = cache["scores"].astype(np.float64, copy=False)
        labels = cache["labels"].astype(np.uint8, copy=False)
        ground_truth_counts = cache["ground_truth_counts"].astype(np.int64)

    if len(image_ids) != N_IMAGES or len(offsets) != N_IMAGES + 1:
        raise ValueError(f"Unexpected cache dimensions: {cache_path}")
    if offsets[0] != 0 or offsets[-1] != len(scores) or len(scores) != len(labels):
        raise ValueError(f"Broken offsets or score/label lengths: {cache_path}")
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError(f"TP/FP labels must be 1/0: {cache_path}")
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores: {cache_path}")

    # Each image's scores are already descending. Flattened cache order is
    # evaluation-ID order; stable sorting therefore matches the evaluator's
    # stable Python score sort for exact ties.
    image_index = np.repeat(
        np.arange(N_IMAGES, dtype=np.int16), np.diff(offsets)
    )
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    sorted_image_index = image_index[order]

    metric_file = (
        PROJECT_RESULTS / f"retinaface_evaluation_metrics_{pipeline}.json"
        if detector == "retinaface"
        else PROJECT_RESULTS / f"yunet_evaluation_metrics_{pipeline}_topk5000.json"
    )
    saved_ap = float(json.loads(metric_file.read_text())["ap50"])
    if abs(saved_ap - float(entry["cached_ap50"])) > 1e-12:
        raise ValueError(f"Cache index and saved AP disagree: {detector}/{pipeline}")

    return {
        "image_ids": image_ids,
        "offsets": offsets,
        "scores_original": scores,
        "labels_original": labels,
        "image_index_original": image_index,
        "scores_sorted": sorted_scores,
        "labels_sorted": sorted_labels,
        "image_index_sorted": sorted_image_index,
        "ground_truth_counts": ground_truth_counts,
        "saved_ap": saved_ap,
    }


def weighted_ap(state, resample_counts):
    """Compute many weighted APs in chunks using the fixed score order."""
    n_resamples = len(resample_counts)
    n_detections = len(state["labels_sorted"])
    labels = state["labels_sorted"].astype(np.float64, copy=False)
    image_index = state["image_index_sorted"]
    gt_counts = state["ground_truth_counts"]
    output = np.empty(n_resamples, dtype=np.float64)

    for start in range(0, n_resamples, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, n_resamples)
        count_block = resample_counts[start:stop]
        # Every detection receives the multiplicity of its source image.
        weights = count_block[:, image_index].astype(np.float64)
        tp_weight = weights.copy()
        tp_weight *= labels[None, :]

        cumulative_tp = np.cumsum(tp_weight, axis=1, dtype=np.float64)
        cumulative_detections = np.cumsum(weights, axis=1, dtype=np.float64)
        precision = np.divide(
            cumulative_tp,
            cumulative_detections,
            out=np.zeros_like(cumulative_tp),
            where=cumulative_detections > 0,
        )
        # This reverse maximum is the same monotone precision envelope used
        # in evaluate_retinaface.py and evaluate_yunet.py.
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]

        total_gt = count_block.astype(np.float64) @ gt_counts.astype(np.float64)
        if np.any(total_gt <= 0):
            raise ValueError("A bootstrap resample has no ground-truth faces.")
        tp_weight /= total_gt[:, None]
        output[start:stop] = np.einsum(
            "ij,ij->i", tp_weight, envelope, optimize=False
        )
        del weights, tp_weight, cumulative_tp, cumulative_detections
        del precision, envelope

    return output


def make_resamples(seed, n_resamples):
    """Draw image indices, then convert each draw to image multiplicities."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, N_IMAGES, size=(n_resamples, N_IMAGES), dtype=np.int16
    )
    counts = np.zeros((n_resamples, N_IMAGES), dtype=np.int16)
    for i, row in enumerate(draws):
        counts[i] = np.bincount(row, minlength=N_IMAGES)
    return draws, counts


def explicit_ap_for_resample(state, drawn_image_indices):
    """Brute-force expanded-copy AP for the weighted-method verification."""
    offsets = state["offsets"]
    pieces = [
        np.arange(offsets[image], offsets[image + 1], dtype=np.int64)
        for image in drawn_image_indices
        if offsets[image + 1] > offsets[image]
    ]
    if pieces:
        expanded_source = np.concatenate(pieces)
    else:
        expanded_source = np.empty(0, dtype=np.int64)
    expanded_scores = state["scores_original"][expanded_source]
    expanded_labels = state["labels_original"][expanded_source].astype(np.float64)

    # Score is primary; original flattened detection index breaks ties. Copies
    # of one detection then remain adjacent, matching the weighted fixed order.
    order = np.lexsort((expanded_source, -expanded_scores))
    total_gt = int(np.sum(
        np.bincount(drawn_image_indices, minlength=N_IMAGES)
        * state["ground_truth_counts"],
        dtype=np.int64,
    ))
    return project_ap_from_sorted_labels(expanded_labels[order], total_gt)


def comparison_specs():
    specs = []
    for pipeline in PIPELINES:
        if pipeline != "Raw":
            specs.append((f"{pipeline} - Raw", pipeline, "Raw", "planned"))
    for left, right in (
        ("Gamma_NLM", "NLM_Gamma"),
        ("Gamma_CLAHE", "CLAHE_Gamma"),
        ("CLAHE_NLM", "NLM_CLAHE"),
        ("Gamma_CLAHE_NLM", "NLM_Gamma_CLAHE"),
    ):
        specs.append((f"{left} - {right}", left, right, "planned"))
    specs.extend([
        ("Gamma_CLAHE - Gamma", "Gamma_CLAHE", "Gamma", "exploratory"),
        ("CLAHE - Gamma", "CLAHE", "Gamma", "exploratory"),
    ])
    return specs


def summarize_comparison(point, distribution):
    se = float(np.std(distribution, ddof=1))
    low, high = np.percentile(distribution, [2.5, 97.5])
    low = float(low)
    high = float(high)
    excludes_zero = bool(low > 0.0 or high < 0.0)
    inside_pm1 = bool(low >= -1.0 and high <= 1.0)
    if excludes_zero:
        label = "distinguishable from zero"
    elif inside_pm1:
        label = "equivalent within +/-1"
    else:
        label = "inconclusive"
    return {
        "estimate": float(point),
        "se": se,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": excludes_zero,
        "inside_pm1": inside_pm1,
        "label": label,
    }


def plot_from_raw(results, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 13), constrained_layout=True)
    for ax, detector in zip(axes, DETECTORS):
        rows = [
            row for row in results
            if row["detector"] == DISPLAY[detector]
            and row["family"] == "planned"
            and row["comparison"].endswith(" - Raw")
        ]
        y = np.arange(len(rows))
        estimates = np.asarray([r["estimate"] for r in rows])
        lower = estimates - np.asarray([r["ci_low"] for r in rows])
        upper = np.asarray([r["ci_high"] for r in rows]) - estimates
        ax.errorbar(estimates, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=3)
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_yticks(y, [r["comparison"].removesuffix(" - Raw") for r in rows])
        ax.invert_yaxis()
        ax.set_title(DISPLAY[detector])
        ax.set_xlabel("AP@0.5 difference from Raw (percentage points)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Planned pipeline differences from Raw (95% bootstrap intervals)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_order_pairs(results, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    pair_names = (
        "Gamma_NLM - NLM_Gamma",
        "Gamma_CLAHE - CLAHE_Gamma",
        "CLAHE_NLM - NLM_CLAHE",
        "Gamma_CLAHE_NLM - NLM_Gamma_CLAHE",
    )
    for ax, detector in zip(axes, DETECTORS):
        rows = [
            next(r for r in results
                 if r["detector"] == DISPLAY[detector]
                 and r["comparison"] == name)
            for name in pair_names
        ]
        y = np.arange(len(rows))
        estimates = np.asarray([r["estimate"] for r in rows])
        lower = estimates - np.asarray([r["ci_low"] for r in rows])
        upper = np.asarray([r["ci_high"] for r in rows]) - estimates
        ax.axvspan(-1.0, 1.0, color="gray", alpha=0.18, label="±1 pp band")
        ax.errorbar(estimates, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=3)
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_yticks(y, pair_names)
        ax.invert_yaxis()
        ax.set_title(DISPLAY[detector])
        ax.set_xlabel("Order-pair AP@0.5 difference (percentage points)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Planned order-pair differences (95% bootstrap intervals)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    # Do not overwrite any pre-existing deliverable.
    existing = [name for name in OUTPUT_NAMES if (OUT_DIR / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    index = json.loads((CACHE_DIR / "index.json").read_text())
    index_by_condition = {
        (entry["detector"], entry["pipeline"]): entry for entry in index
    }
    if len(index_by_condition) != 24:
        raise ValueError("Cache index must contain exactly 24 distinct conditions.")

    states = {}
    saved_aps = np.empty((len(DETECTORS), len(PIPELINES)), dtype=np.float64)
    expected_ids = None
    # Load and globally sort each condition once.
    for d, detector in enumerate(DETECTORS):
        for p, pipeline in enumerate(PIPELINES):
            state = load_condition(detector, pipeline, index_by_condition)
            if expected_ids is None:
                expected_ids = state["image_ids"]
            elif not np.array_equal(state["image_ids"], expected_ids):
                raise ValueError("Cache image IDs/order differ across conditions.")
            states[(detector, pipeline)] = state
            saved_aps[d, p] = state["saved_ap"]

    # First verification: unit weights reproduce all saved APs.
    unit_counts = np.ones((1, N_IMAGES), dtype=np.int16)
    for d, detector in enumerate(DETECTORS):
        for p, pipeline in enumerate(PIPELINES):
            actual = weighted_ap(states[(detector, pipeline)], unit_counts)[0]
            if not np.isclose(actual, saved_aps[d, p], rtol=0.0, atol=1e-12):
                raise AssertionError(
                    f"Unit-weight AP mismatch: {detector}/{pipeline}: "
                    f"{actual} vs {saved_aps[d, p]}"
                )
    print("Unit-weight AP check passed for all 24 conditions.", flush=True)

    # The same seeded image draws are reused for every condition (paired).
    all_draws, all_counts = make_resamples(SEED, MAX_RESAMPLES)
    replay_draws, replay_counts = make_resamples(SEED, MAX_RESAMPLES)
    if not np.array_equal(all_draws, replay_draws) or not np.array_equal(all_counts, replay_counts):
        raise AssertionError("The fixed seed did not reproduce the same resamples.")

    # Benchmark 1,000 resamples first; extend to 2,000 if it is reasonable.
    start = time.perf_counter()
    first = np.empty((len(DETECTORS), FIRST_RESAMPLES, len(PIPELINES)), dtype=np.float64)
    for d, detector in enumerate(DETECTORS):
        for p, pipeline in enumerate(PIPELINES):
            first[d, :, p] = weighted_ap(
                states[(detector, pipeline)], all_counts[:FIRST_RESAMPLES]
            )
            print(f"Completed first 1,000: {detector}/{pipeline}", flush=True)
    first_seconds = time.perf_counter() - start

    if first_seconds <= REASONABLE_SECONDS:
        second_start = time.perf_counter()
        second = np.empty_like(first)
        for d, detector in enumerate(DETECTORS):
            for p, pipeline in enumerate(PIPELINES):
                second[d, :, p] = weighted_ap(
                    states[(detector, pipeline)], all_counts[FIRST_RESAMPLES:MAX_RESAMPLES]
                )
                print(f"Completed second 1,000: {detector}/{pipeline}", flush=True)
        second_seconds = time.perf_counter() - second_start
        ap_distributions = np.concatenate([first, second], axis=1)
        n_resamples = MAX_RESAMPLES
    else:
        second_seconds = 0.0
        ap_distributions = first
        n_resamples = FIRST_RESAMPLES
    primary_seconds = first_seconds + second_seconds
    print(
        f"Bootstrap calculation: {n_resamples} resamples, "
        f"first 1,000={first_seconds:.2f}s, second 1,000={second_seconds:.2f}s.",
        flush=True,
    )

    # Determinism check: replay the complete selected run with the same seed.
    replay_start = time.perf_counter()
    replay = np.empty_like(ap_distributions)
    replay_counts_used = all_counts[:n_resamples]
    for d, detector in enumerate(DETECTORS):
        for p, pipeline in enumerate(PIPELINES):
            replay[d, :, p] = weighted_ap(
                states[(detector, pipeline)], replay_counts_used
            )
    replay_seconds = time.perf_counter() - replay_start
    if not np.array_equal(ap_distributions, replay):
        raise AssertionError("Full same-seed replay did not match exactly.")
    print(f"Full same-seed replay passed ({replay_seconds:.2f}s).", flush=True)

    # Brute-force check: expand 20 resamples for every condition, then sort.
    brute_max_difference = 0.0
    for b in range(20):
        for d, detector in enumerate(DETECTORS):
            for p, pipeline in enumerate(PIPELINES):
                state = states[(detector, pipeline)]
                explicit = explicit_ap_for_resample(state, all_draws[b])
                weighted = ap_distributions[d, b]
                if abs(explicit - weighted[p]) > 1e-12:
                    raise AssertionError(
                        f"Brute-force AP mismatch at resample {b}, "
                        f"{detector}/{pipeline}: {explicit} vs {weighted[p]}"
                    )
                brute_max_difference = max(
                    brute_max_difference, abs(explicit - weighted[p])
                )
    print(
        "Brute-force expansion passed for 20 resamples × 24 conditions; "
        f"max absolute AP difference={brute_max_difference:.3g}.",
        flush=True,
    )

    # Self-comparison must be exactly zero with a zero-width interval.
    for d in range(len(DETECTORS)):
        self_diff = ap_distributions[d, :, 0] - ap_distributions[d, :, 0]
        if not np.array_equal(self_diff, np.zeros(n_resamples)):
            raise AssertionError("Self-comparison is not exactly zero.")
        if np.percentile(self_diff, [2.5, 97.5]).tolist() != [0.0, 0.0]:
            raise AssertionError("Self-comparison interval is not [0, 0].")

    comparisons = []
    for d, detector in enumerate(DETECTORS):
        for name, left, right, family in comparison_specs():
            li = PIPELINES.index(left)
            ri = PIPELINES.index(right)
            point = (saved_aps[d, li] - saved_aps[d, ri]) * 100.0
            distribution = (ap_distributions[d, :, li] - ap_distributions[d, :, ri]) * 100.0
            summary = summarize_comparison(point, distribution)
            saved_difference = saved_aps[d, li] - saved_aps[d, ri]
            if np.sign(point) != np.sign(saved_difference):
                raise AssertionError(f"Point-estimate sign mismatch: {detector}/{name}")
            comparisons.append({
                "detector": DISPLAY[detector],
                "comparison": name,
                "family": family,
                **summary,
            })

    # Save distributions and deliverables only after all verification passes.
    np.savez_compressed(
        OUT_DIR / "bootstrap_ap_distributions.npz",
        detectors=np.asarray([DISPLAY[d] for d in DETECTORS], dtype="U32"),
        pipelines=np.asarray(PIPELINES, dtype="U32"),
        image_ids=expected_ids.astype("U16"),
        resample_counts=all_counts[:n_resamples],
        ap_distributions=ap_distributions,
        seed=np.asarray([SEED], dtype=np.int64),
        n_resamples=np.asarray([n_resamples], dtype=np.int64),
    )

    comparison_frame = pd.DataFrame(comparisons, columns=[
        "detector", "comparison", "family", "estimate", "se", "ci_low",
        "ci_high", "excludes_zero", "inside_pm1", "label",
    ])
    comparison_frame.to_csv(OUT_DIR / "bootstrap_results.csv", index=False)

    ap_rows = []
    for d, detector in enumerate(DETECTORS):
        for p, pipeline in enumerate(PIPELINES):
            values = ap_distributions[d, :, p] * 100.0
            low, high = np.percentile(values, [2.5, 97.5])
            ap_rows.append({
                "detector": DISPLAY[detector],
                "pipeline": pipeline,
                "ap50_point_estimate": saved_aps[d, p] * 100.0,
                "bootstrap_se": float(np.std(values, ddof=1)),
                "ci_low": float(low),
                "ci_high": float(high),
                "n_resamples": n_resamples,
                "seed": SEED,
            })
    pd.DataFrame(ap_rows).to_csv(OUT_DIR / "ap_with_intervals.csv", index=False)

    plot_from_raw(comparisons, OUT_DIR / "difference_from_raw.png")
    plot_order_pairs(comparisons, OUT_DIR / "order_pair_differences.png")

    readme = f"""Paired image bootstrap for AP@0.5

Settings
- Seed: {SEED}
- Resamples: {n_resamples}
- Images per resample: {N_IMAGES}, sampled with replacement.
- Pairing: identical image draws across pipelines within each detector (also shared across detectors).
- Runtime: first 1,000 = {first_seconds:.2f} s; second 1,000 = {second_seconds:.2f} s; primary run = {primary_seconds:.2f} s; full same-seed replay = {replay_seconds:.2f} s.
- Processing chunk: {CHUNK_SIZE} resamples.
- Tie handling: one stable descending score sort per condition; original cache order breaks equal-score ties.
- AP: project all-points interpolation with reverse precision envelope; weighted TP/FP cumulative sums use float64.

Checks
- Unit weights reproduced all 24 saved AP values within 1e-12.
- Explicit expanded-list AP matched the weighted method for 20 resamples × 24 conditions; maximum absolute difference {brute_max_difference:.3g}.
- Self-comparisons are exactly 0 with interval [0, 0].
- Every comparison point-estimate sign matches the difference between saved APs.
- Full rerun with the same seed produced identical bootstrap AP arrays.
- Pairing and cache image order checks passed.

Unexpected behavior: none.
"""
    (OUT_DIR / "README.txt").write_text(readme, encoding="utf-8")
    print(f"Saved {n_resamples} paired resamples and all requested outputs in {OUT_DIR}.")


if __name__ == "__main__":
    main()
