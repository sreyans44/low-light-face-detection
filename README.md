# DARK FACE low-light detector project

## Project map

- `data/`: fixed tuning and evaluation image IDs.
- `models/yunet/`: YuNet ONNX model.
- `retinaface/`: RetinaFace implementation, checkpoint, collector, and
  visual checker.
- `results/`: saved predictions, metrics, preprocessing timings, and visual
  checks.
- `project_config.py`: shared dataset paths and detector baselines.

### Root scripts by task

| Task | Files |
|---|---|
| Dataset and splits | `check_dataset.py`, `create_splits.py`, `dataset_loader.py`, `validate_annotations.py` |
| Detection and evaluation | `collect_yunet_predictions.py`, `evaluate_yunet.py`, `evaluate_retinaface.py` |
| Benchmarks | `benchmark_preprocessing.py`, `benchmark_yunet.py` |
| Analysis | `analyze_face_sizes.py`, `analyze_size_recall.py` |
| YuNet diagnostics | `inspect_yunet_output.py`, `test_yunet.py`, `test_yunet_threshold.py`, `visualize_yunet.py` |
| Environment checks | `test.py`, `test_opencv.py`, `test_pytorch.py` |

## Current detector baselines

These settings match the current collectors and saved tuning predictions; they
are reproducible baselines, not proven optimal parameters.

| Detector | Confidence | NMS | Top-K | Post-NMS limit |
|---|---:|---:|---:|---:|
| YuNet | 0.001 | 0.3 | 5,000 | handled by OpenCV |
| RetinaFace ResNet-50 | 0.001 | 0.4 | 10,000 | 10,000 |

The confidence threshold sweep in `test_yunet_threshold.py` intentionally
varies confidence while holding NMS and Top-K at the shared baseline.

## Main workflow

1. Check data and annotations with `check_dataset.py` and
   `validate_annotations.py`.
2. Keep the fixed split files in `data/`; do not regenerate them during a
   comparison.
3. Collect tuning predictions with the detector collectors.
4. Evaluate saved predictions with `evaluate_yunet.py` and
   `evaluate_retinaface.py`.
5. Benchmark preprocessing with `benchmark_preprocessing.py`.
6. Use the evaluation split only for the final comparison after settings are
   fixed.

Run project scripts from the project root. Dataset files are expected under
`~/Downloads/DarkFace_Train_2021`. Results are saved under `results/`.

## Existing YuNet artifacts

The saved predictions named yunet_tuning_predictions_topk10000.json and
yunet_tuning_metrics.json are historical 10k results. The current collector
writes yunet_tuning_predictions_topk5000.json, and the current evaluator writes
a separate 5k metrics file. Existing result files are preserved.
