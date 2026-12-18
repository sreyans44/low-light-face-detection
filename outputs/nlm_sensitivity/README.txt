NLM Strength Sensitivity (TUNING split only)

- Started: 2026-12-08T00:40:51+05:30
- Finished / experiments frozen: 2026-12-08T00:50:19+05:30
- Stop deadline set before execution: 2026-12-08T02:00:00+05:30.
- Runtime: 9.47 minutes.
- Evaluation freeze: no additional detector or bootstrap experiment runs after this analysis completed.
- IDs: saved seed-42 tuning split (100 images). The tuning/evaluation overlap assertion against the first 500 evaluation IDs passed with zero overlaps.
- Only evaluation_ids.json was read for the overlap assertion; no 500-image predictions, metrics, or bootstrap outputs were accessed. This report does not compare h=10 values with the 500-image evaluation results.

Settings
- NLM: cv2.fastNlMeansDenoisingColored, h = hColor in {3, 5, 10}, template window 7, search window 21.
- Gamma: 1.5. Pipelines at each NLM strength: NLM, Gamma_NLM, NLM_Gamma; Raw and Gamma were each run once per detector.
- Detectors: RetinaFace ResNet50 and YuNet, CPU only.
- RetinaFace: confidence=0.001, top-K=15000, NMS=0.4, keep-top-K=10000; PyTorch threads=4.
- YuNet: confidence=0.001, NMS=0.3, top-K=5000, CPU target; OpenCV threads=10.
- AP@0.5 was calculated with evaluate_retinaface.py and evaluate_yunet.py (greedy one-to-one matching at IoU 0.5; all-points precision-envelope AP).
- Paired weighted bootstrap reused outputs/bootstrap/run_bootstrap.py: 1000 resamples, seed 42, 100 images/resample; the same resample counts were shared across all 22 conditions.
- Comparisons are labelled sensitivity analysis, exploratory. No p-values were computed.

Checks
- Unit weights reproduced full-sample AP for all 22 detector-condition rows within 1e-12.
- Explicit expanded-list bootstrap matched the weighted method on 10 resamples for all 22 rows; maximum AP difference 5e-16.
- Fixed-seed resampling reproduced identical draw indices and multiplicity counts.
- Median direct NLM runtime per image: h=3 165.181 ms; h=5 164.650 ms; h=10 164.942 ms.

Software
- python 3.11.18; opencv 5.1.0; numpy 2.4.6; pandas 3.1.2; torch 2.15.0; matplotlib 3.11.2

Prediction JSON files use the project's image-ID-to-detections format and are stored beside these reports.
