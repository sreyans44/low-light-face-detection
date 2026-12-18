# Lowlight project blueprint

This document maps the project as it exists now. It is an orientation guide; it does not change the experiment configuration or explain every line of implementation. The project root is `/Users/sreyans/lowlight`.

## Project at a glance

The project evaluates face detection on the DARK FACE low-light dataset. It applies fixed image preprocessing pipelines, runs RetinaFace ResNet50 and YuNet, saves predictions, and evaluates AP@0.5. It also contains tuning/evaluation split IDs, diagnostics, latency measurements, and a separate NLM-strength sensitivity study.

Main flow:

```text
data split IDs ──> load image and annotation ──> preprocess ──> detector
                                                        │
                                                        v
saved predictions ──> AP evaluator ──> metrics and analyses
```

## Top-level folders

| Path | What it contains / does |
|---|---|
| `.venv/` | Project's local Python virtual environment and installed packages. It is machine-specific and large; do not edit its files by hand. |
| `__pycache__/` | Python bytecode generated when root modules are imported. Disposable cache, not source. |
| `data/` | Ordered lists of image IDs used for tuning and held-out evaluation. The dataset images and labels themselves are expected outside this folder. |
| `models/yunet/` | YuNet ONNX model used by OpenCV's face detector. |
| `outputs/` | Reports and scripts for CPU latency benchmarks, NLM-strength sensitivity, saved-output audits, bootstrap intervals, and paper-ready result tables/figures. |
| `results/` | Main experiment predictions, metrics, preprocessing benchmark artifacts, and visual checks. This includes historical and current files. |
| `retinaface/` | Vendored RetinaFace implementation, pretrained checkpoint, collector, and related evaluation utilities. |

## Root files

| File | Purpose |
|---|---|
| `README.md` | Project overview, workflow, shared detector settings, and notes about historical YuNet outputs. Start here before running scripts. |
| `project_config.py` | Central paths, dataset location, model location, and detector thresholds/caps shared by scripts. |
| `project_io.py` | Shared helpers for atomic JSON output, loading/validating split IDs, and checking prediction IDs. |
| `dataset_loader.py` | Loads an image and its DARK FACE label file, checking the annotation face count. |
| `preprocessing.py` | Implements the Raw, Gamma, CLAHE, NLM, and ordered-combination pipelines used by collectors. CLAHE operates on the LAB luminance channel. |
| `create_splits.py` | Builds the fixed 100-image tuning split and remaining evaluation split using seed 42. It refuses to overwrite existing split files unless explicitly forced. |
| `check_dataset.py` | Counts image and label files and reports unmatched IDs. |
| `validate_annotations.py` | Checks label parsing, annotation counts, readable images, and box bounds. |
| `collect_yunet_predictions.py` | Runs YuNet over the selected split and pipeline, then saves prediction JSON and per-image runtime metadata. Accepts `--split` and `--pipeline`. |
| `evaluate_yunet.py` | Evaluates a saved YuNet prediction file at IoU 0.5 and writes metric JSON. |
| `evaluate_retinaface.py` | Evaluates saved RetinaFace predictions at IoU 0.5 and writes metric JSON. |
| `benchmark_preprocessing.py` | Earlier preprocessing timing script using a tuning subset; its settings differ from the later latency runs. |
| `benchmark_yunet.py` | Earlier YuNet timing/throughput experiment on tuning images. |
| `analyze_face_sizes.py` | Summarizes face width, height, and area from tuning labels. |
| `analyze_size_recall.py` | Computes YuNet tuning recall by ground-truth face-size groups. |
| `inspect_yunet_output.py` | Runs YuNet on a tuning image and prints its raw output for inspection. |
| `visualize_preprocessing.py` | Writes example enhanced images for a reproducible sample from the tuning split. |
| `visualize_yunet.py` | Draws YuNet detections and ground truth on tuning images. |
| `test_yunet.py` | Small YuNet detector diagnostic on a tuning image. |
| `test_yunet_threshold.py` | Checks how YuNet detection counts vary across confidence thresholds on tuning images. |
| `test_preprocessing.py` | Runs each preprocessing pipeline on one image and checks basic output shape/dtype. |
| `test.py` | Prints OpenCV, PyTorch, and NumPy versions as a quick environment check. |
| `test_pytorch.py` | Checks that a small PyTorch CPU tensor operation works and reports MPS availability. |
| `test_opencv.py` | Opens an OpenCV GUI window with a sample drawing; requires an interactive display. |
| `environment.txt` | Captured package versions for reproducing the environment. |
| `experiment_freeze.txt` | Freeze manifest with hardware, environment, split sizes, configuration hash, and experiment scope. |
| `.DS_Store` | macOS Finder display metadata; not project source. |

## `data/`

| File | Purpose |
|---|---|
| `tuning_ids.json` | Fixed ordered list of 100 tuning image IDs. Used for development and the NLM sensitivity analysis. |
| `evaluation_ids.json` | Fixed ordered list of 5,900 held-out evaluation IDs. Main saved detector predictions cover the first 500 IDs in this order. |

Image and label files are expected under `~/Downloads/DarkFace_Train_2021/image/` and `~/Downloads/DarkFace_Train_2021/label/`, as set in `project_config.py`; those files are not stored in this project tree.

## `models/`

`models/yunet/face_detection_yunet_2023mar.onnx` is the YuNet ONNX model loaded by OpenCV. The RetinaFace checkpoint is stored separately under `retinaface/weights/`.

## `retinaface/`

This is the RetinaFace ResNet50 implementation used by the project. It includes:

| Path | Purpose |
|---|---|
| `collect_retinaface_predictions.py` | Project collector that loads the configured model, applies preprocessing, runs inference, and saves predictions/runtime metadata. |
| `models/` | RetinaFace network and model-definition code. |
| `layers/` | Prior-box generation and training/loss-related layer code. |
| `utils/` | Bounding-box utilities, CPU NMS, timers, and related helpers. |
| `data/` | RetinaFace training data/configuration and augmentation utilities; not the DARK FACE project split files. |
| `weights/retinaface-resnet-50.pth` | Pretrained RetinaFace ResNet50 checkpoint used for inference. |
| `widerface_evaluate/` | Vendored WIDER FACE evaluation helpers and ground-truth data. |
| `convert_to_onnx.py`, `detect.py`, `train.py` | General RetinaFace repository utilities; the project evaluation uses its collector, not a training run. |
| `test_fddb.py`, `test_widerface.py`, `visualize_retinaface.py` | Upstream-style detector/evaluation visualization utilities. |
| `requirements.txt`, `README.md`, `LICENSE.MIT` | Upstream dependency notes, documentation, and license. |
| `curve/`, `test.jpg`, `.git/` | Upstream sample images/plots and the vendored repository's own Git metadata. The presence of this nested `.git` does not make the project root itself a Git repository. |

## `results/`

This folder holds the main experiment outputs. Many filenames are systematic; the detector name, split, pipeline, and top-K suffix identify the run. The frozen current evaluation set is the 24 detector/pipeline conditions for the first 500 evaluation IDs; use `experiment_freeze.txt`, split metadata, and top-K settings to distinguish those files from legacy results.

### Prediction files

- `retinaface_{tuning|evaluation}_predictions_{PIPELINE}_topk15000.json`
- `yunet_{tuning|evaluation}_predictions_{PIPELINE}_topk5000.json`

Each prediction JSON maps image IDs to detections (bounding boxes and confidence scores). The evaluation files cover the first 500 evaluation IDs for each of the 12 pipelines. Tuning files hold the corresponding tuning runs; RetinaFace also has some older top-K variants.

Matching `*_metadata.json` sidecars store per-image collector metadata, including runtime. They describe collector output and should be kept with their matching prediction file.

### Metric files

- `retinaface_{tuning|evaluation}_metrics[_PIPELINE].json`
- `yunet_{tuning|evaluation}_metrics[_PIPELINE]_topk5000.json`

These contain the project's AP@0.5 score, image/ground-truth/prediction counts, and detector settings. Suffix differences reflect naming conventions from earlier runs; check the split and top-K in the JSON before using a file.

### Other contents

| Path | Purpose |
|---|---|
| `preprocessing_benchmark.csv` | Earlier preprocessing timing results. Use the later `outputs/latency/` reports for the completed latency work. |
| `preprocessing_comparison.png` | Plot based on the earlier preprocessing benchmark. |
| `preprocessing_visualizations/` | Example preprocessed tuning images. |
| `retinaface_visual_check/` | RetinaFace detection/ground-truth image diagnostics. |
| `yunet_visual_check/` | YuNet detection/ground-truth image diagnostics. |
| `yunet_first_detection.jpg` | Early single-image YuNet diagnostic output. |
| `retinaface_tuning_predictions.json`, `retinaface_tuning_predictions_001.json`, `retinaface_tuning_predictions_0001.json` | Legacy RetinaFace tuning prediction files from earlier threshold/configuration experiments; inspect their contents before treating them as current outputs. |
| `yunet_tuning_predictions.json`, `yunet_tuning_predictions_topk10000.json`, `yunet_tuning_metrics.json` | Historical YuNet files. The README notes that the top-K 10,000 prediction/metric names are legacy; the current configured collector uses top-K 5,000. |
| `.DS_Store` | macOS Finder metadata. |

## `outputs/`

### `outputs/latency/`

First CPU latency benchmark and preprocessing reproducibility validation.

| File | Purpose |
|---|---|
| `run_latency.py` | Script for the first benchmark. |
| `latency_results.csv` | Preprocessing and detector timing measurements. |
| `total_cost.csv` | Estimated preprocessing-plus-detector cost table. |
| `latency_repeatability.csv` | Repeat-subset comparison of timing medians. |
| `preprocessing_reproducibility.json` | In-memory repeated-preprocessing validation report. |
| `README.txt` | Hardware, software, settings, variance notes, and benchmark caveats. |

### `outputs/latency_v2/`

Follow-up benchmark measuring detector latency across all 12 pipelines, preprocessing thread/drift behavior, and a small saved-detection comparison.

| File | Purpose |
|---|---|
| `run_latency_v2.py` | Measurement and reporting script. |
| `detector_latency_all_pipelines.csv` | Detector timing by detector, pipeline, and session. |
| `detector_session_changes.csv` | Session-to-session median changes. |
| `detector_pipeline_orders.csv` | Shuffled pipeline order used for detector sessions. |
| `detector_run_times.json` | Session runtime metadata. |
| `preprocessing_thread_latency_trimmed.csv` | Trimmed preprocessing timing results for supported thread configurations. |
| `preprocessing_thread_changes_trimmed.csv` | Session-to-session preprocessing changes. |
| `preprocessing_thread_run_times_trimmed.csv` | Runtime details for those sessions. |
| `preprocessing_pipeline_orders_trimmed.csv` | Shuffled preprocessing order. |
| `thread_control_quick_test.json` | OpenCV thread-control test results. |
| `saved_detection_comparison.csv`, `saved_detection_comparison_summary.json` | Small comparison of current detections against saved predictions. |
| `environment.json` | Captured runtime/hardware environment information. |
| `README.txt` | Settings, results summary, OpenCV GCD thread limitation, run times, and variance notes. |

### `outputs/paper_results/`

A saved-results-only report builder for paper tables, figures, and source-traceable values. It reads frozen evaluation predictions and metric JSONs, paired-bootstrap summaries/distributions and per-image caches, latency reports, saved-output audits, NLM sensitivity outputs, split IDs, and freeze/environment records. It does not run detectors, collectors, evaluators, bootstrap sampling, latency measurements, or sensitivity experiments.

| File or pattern | Purpose |
|---|---|
| `build_paper_results.py` | Regenerates all paper tables, figures, claims checks, number ledger, README, and input manifest from saved files. Run from the project root with `.venv/bin/python outputs/paper_results/build_paper_results.py`. |
| `T1_*.csv` / `.tex` | AP@0.5 point estimates and paired-bootstrap 95% intervals for 12 pipelines and both detectors. |
| `T2_*.csv` / `.tex` | Paired differences from Raw. |
| `T3_*.csv` / `.tex` | Planned operation-order comparisons and exploratory comparisons, including NLM-associated pipelines versus Gamma. |
| `T4*_*.csv` / `.tex` | Long-run preprocessing latency, trimmed preprocessing sessions and drift, detector sessions, estimated total cost, and detector session changes. The sequential candidate is named `sequential (setNumThreads(0))` to reflect the OpenCV GCD backend limitation. |
| `T5_*.csv` / `.tex` | Project evaluator AP versus the COCO cross-check, with differences from Raw. |
| `T6*_*.csv` / `.tex` | NLM-strength AP, exploratory tuning-split comparisons, and median NLM runtime by strength. |
| `F1_*.png` / `.pdf` through `F4_*.png` / `.pdf` | Differences from Raw, planned order-pair differences, AP versus estimated total latency, and tuning-only NLM sensitivity figures. |
| `results_numbers.json` | Quote-ready numerical results with source-file provenance. |
| `claims_check.csv` | PASS/FAIL checks for the prewritten claims; the script reports failures without altering claim criteria. |
| `MANIFEST.csv` | SHA-256, size, output use, and current/legacy status for every file under `results/`, plus the other report inputs. |
| `uncertain_files.csv` | Files that could not be hashed or classified; empty when none are found. |
| `README.md` | Regeneration instructions, input/caveat notes, and validation summary. |

The metric JSONs are the point-estimate source for the main evaluation. The builder checks their AP values against `outputs/bootstrap/ap_with_intervals.csv` after converting the JSON fractions to percentages, and checks unit-weight AP from the saved caches. Estimated total latency is calculated from the long-run preprocessing median plus the matching pipeline's detector median for each session; the old `outputs/latency/total_cost.csv` is superseded. NLM-strength results remain separate and are explicitly marked as exploratory tuning-split results.

### `outputs/nlm_sensitivity/`

Tuning-only sensitivity study for NLM strengths h=hColor in {3,5,10}.

| File | Purpose |
|---|---|
| `run_nlm_sensitivity.py` | Reproduction script for the sensitivity study. |
| `nlm_sensitivity_ap.csv` | AP and bootstrap intervals per detector/condition. |
| `nlm_sensitivity_comparisons.csv` | Paired exploratory comparison results. |
| `nlm_sensitivity_bootstrap_distributions.npz` | Saved bootstrap AP distributions. |
| `retinaface_nlm_sensitivity.png`, `yunet_nlm_sensitivity.png` | AP-versus-strength plots for each detector. |
| `*_tuning_predictions_*_h*.json` | Saved tuning detections for the NLM-strength conditions. |
| `manifest.json` | Machine-readable run manifest/settings. |
| `README.txt` | Split assertion, settings, checks, runtime, and experiment freeze note. |

## Reproducibility and handling notes

- The project root has no Git repository. `experiment_freeze.txt` says a full folder backup accompanies the manifest.
- Fixed split IDs are important: regenerating them changes which images belong to tuning/evaluation. `create_splits.py --force` overwrites them.
- Evaluation prediction/metric files are saved results. Do not rerun collectors or evaluators over these names unless intentionally replacing them and retaining a backup.
- The data path is machine-specific and points outside this folder. A copied project needs the dataset path adjusted in configuration or the expected dataset directory present.
- The virtual environment is large and platform-specific; `environment.txt` is the portable package version record.
- Some similarly named prediction/metric files are historical. Use the split, pipeline, top-K suffix, metadata, and freeze manifest together to determine which run a file belongs to. `outputs/paper_results/MANIFEST.csv` records this classification and hashes the files.
