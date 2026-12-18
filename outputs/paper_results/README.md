# Paper results regeneration

Run `python outputs/paper_results/build_paper_results.py` from the project root. The script uses saved predictions, metric JSONs, bootstrap distributions and caches, latency CSV/JSON files, sensitivity outputs, split lists, and freeze/environment records. It does not invoke detectors, collectors, evaluators, bootstrap sampling, latency measurements, or sensitivity experiments. Generated files are written only to `outputs/paper_results/`.

## Inputs and checks

Exact input paths, SHA-256 values, sizes, and output uses are listed in `MANIFEST.csv`; every file under `results/` also has a `current` or `legacy` status.

- The 24 current evaluation prediction JSONs are identified by the `evaluation` split, detector top-K filename suffix, matching metadata sidecars and frozen settings in `experiment_freeze.txt`. Each was checked for the first 500 `evaluation_ids.json` entries in the saved order.
- The metric JSON AP is the primary source for point estimates. Metric JSON AP is stored as a fraction and is converted to percent for tables. It was checked against `ap_with_intervals.csv` within 1e-9 percentage points.
- The saved bootstrap contains 1,000 paired resamples (seed 42); bootstrap AP is stored as fractions. Unit-weight AP recomputed from all 24 saved caches matched the metric JSONs; maximum absolute error was 0 AP fraction.
- Existing `bootstrap_results.csv` comparison rows were consistent with the paired distributions. The output comparison tables use paired distribution differences and full-sample point estimates.
- All non-current files under `results/` are marked legacy in `MANIFEST.csv`; the cache index contains relative filenames. `uncertain_files.csv` lists any files that could not be hashed or classified.

## Caveats

- AP follows the project's custom evaluator; the COCO cross-check is reported separately.
- Pre-NMS truncation cannot be checked from the saved final detections.
- Detector latency varies by preprocessing pipeline. The recorded session-to-session drift is available in the source inputs; timing should be treated as hardware-specific, with roughly ±20% variation possible for some rows.
- The OpenCV build reports a GCD backend. The sequential candidate is labelled `sequential (setNumThreads(0))`; it is not described as a one-thread configuration.
- `outputs/latency/total_cost.csv` was treated as superseded and was not used; totals are estimated as the long-run preprocessing median plus that pipeline's detector median for each session. F3 uses the mean of the two session-specific total medians for display on a log x-axis.
- NLM sensitivity values use the tuning split (100 images) and are exploratory; they are not compared with the 500-image evaluation results.

## Claim checks

Overall: all PASS. Claims are reported as written; the script does not change a claim to make it pass.
