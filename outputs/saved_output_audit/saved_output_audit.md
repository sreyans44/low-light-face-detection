# Saved output audit

## Prediction IDs and caps

All 24 detector/pipeline prediction files and metadata sidecars contain the first 500 IDs from `evaluation_ids.json` in the exact same order. The input images are 1080×720.

| Detector | Pipeline | Maximum saved/image | Final output cap | Images at cap |
|---|---|---:|---:|---:|
| retinaface | Raw | 3,223 | 10,000 | 0 |
| retinaface | Gamma | 2,887 | 10,000 | 0 |
| retinaface | CLAHE | 2,575 | 10,000 | 0 |
| retinaface | NLM | 3,959 | 10,000 | 0 |
| retinaface | Gamma_NLM | 4,658 | 10,000 | 0 |
| retinaface | NLM_Gamma | 4,804 | 10,000 | 0 |
| retinaface | CLAHE_NLM | 3,986 | 10,000 | 0 |
| retinaface | NLM_CLAHE | 4,581 | 10,000 | 0 |
| retinaface | CLAHE_Gamma | 2,640 | 10,000 | 0 |
| retinaface | Gamma_CLAHE | 2,629 | 10,000 | 0 |
| retinaface | Gamma_CLAHE_NLM | 4,242 | 10,000 | 0 |
| retinaface | NLM_Gamma_CLAHE | 5,653 | 10,000 | 0 |
| yunet | Raw | 2,943 | 5,000 | 0 |
| yunet | Gamma | 2,975 | 5,000 | 0 |
| yunet | CLAHE | 2,994 | 5,000 | 0 |
| yunet | NLM | 2,418 | 5,000 | 0 |
| yunet | Gamma_NLM | 2,392 | 5,000 | 0 |
| yunet | NLM_Gamma | 2,417 | 5,000 | 0 |
| yunet | CLAHE_NLM | 2,581 | 5,000 | 0 |
| yunet | NLM_CLAHE | 2,382 | 5,000 | 0 |
| yunet | CLAHE_Gamma | 2,969 | 5,000 | 0 |
| yunet | Gamma_CLAHE | 3,031 | 5,000 | 0 |
| yunet | Gamma_CLAHE_NLM | 2,532 | 5,000 | 0 |
| yunet | NLM_Gamma_CLAHE | 2,182 | 5,000 | 0 |

RetinaFace uses `TOP_K=15,000` before NMS and `KEEP_TOP_K=10,000` after NMS; YuNet uses `TOP_K=5,000`. No saved condition reached its final output cap. **Pre-NMS truncation cannot be checked image-by-image from the saved prediction outputs** because they contain only final post-NMS detections; they do not retain the pre-NMS candidate lists.

## Bootstrap cache

Per-image ranked score/TP-FP caches were written for all 24 conditions in `saved_output_audit/bootstrap_cache`. Each NPZ stores image IDs in evaluation order, offsets into descending per-image scores, TP (`1`) / FP (`0`) labels, GT counts, IoU threshold, and cap. AP recomputed from every cache matches the saved project AP.

## YuNet out-of-bounds and large boxes

Out of bounds means any inclusive `xyxy` coordinate lies outside `[0,1079] × [0,719]`. Large means the un-clipped box area is greater than 25% of the full image area. Counts pool all 12 pipelines, so each image is counted once per condition.

| Group | Count | Share of all YuNet detections | Mean score | Median | P90 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Out of bounds | 718,659 | 7.21% | 0.00500 | 0.00231 | 0.00915 | 0.86462 |
| Area > 25% | 10,504 | 0.11% | 0.04073 | 0.03641 | 0.07279 | 0.26784 |
| Either condition | 718,841 | 7.22% | 0.00501 | 0.00232 | 0.00916 | 0.86462 |

Clipping for AP used inclusive coordinates, clipped to the image pixel bounds; detections with no image intersection were dropped.

| Pipeline | Original AP@0.5 | Clipped AP@0.5 | Change | Partially clipped | Fully outside/invalid dropped |
|---|---:|---:|---:|---:|---:|
| Raw | 14.410% | 14.475% | +0.065 pp | 46,193 | 13,712 |
| Gamma | 24.727% | 24.750% | +0.023 pp | 44,467 | 15,590 |

Clipping barely changes AP for Raw and Gamma. The primary results use the original saved boxes; this sensitivity check can be noted briefly in Methods.

## Project AP and pycocotools AP

COCO was run at IoU 0.50, with maxDets matching each detector’s final output cap and inclusive `xyxy` to `xywh` conversion. Delta columns show percentage-point changes from Raw. The full 12-pipeline ranking is identical between the project evaluator and COCO for both detectors.

### RetinaFace

| Pipeline | Project AP@0.5 | Δ Raw | COCO AP@0.5 | Δ Raw |
|---|---:|---:|---:|---:|
| Gamma_CLAHE | 34.616% | +7.118 pp | 34.788% | +7.068 pp |
| Gamma | 34.238% | +6.740 pp | 34.382% | +6.661 pp |
| CLAHE_Gamma | 32.508% | +5.009 pp | 32.676% | +4.956 pp |
| CLAHE | 29.448% | +1.950 pp | 29.663% | +1.942 pp |
| Gamma_CLAHE_NLM | 28.242% | +0.744 pp | 28.458% | +0.737 pp |
| Gamma_NLM | 27.644% | +0.145 pp | 27.870% | +0.149 pp |
| Raw | 27.498% | +0.000 pp | 27.721% | +0.000 pp |
| NLM_Gamma | 24.601% | -2.897 pp | 24.847% | -2.873 pp |
| NLM_Gamma_CLAHE | 23.398% | -4.100 pp | 23.649% | -4.072 pp |
| CLAHE_NLM | 21.987% | -5.511 pp | 22.270% | -5.451 pp |
| NLM_CLAHE | 21.678% | -5.820 pp | 21.946% | -5.774 pp |
| NLM | 20.522% | -6.977 pp | 20.804% | -6.916 pp |

Mean absolute project/COCO gap: 0.224 pp; maximum: 0.283 pp.

### YuNet

| Pipeline | Project AP@0.5 | Δ Raw | COCO AP@0.5 | Δ Raw |
|---|---:|---:|---:|---:|
| Gamma | 24.727% | +10.317 pp | 24.988% | +10.244 pp |
| Gamma_CLAHE | 24.638% | +10.227 pp | 24.882% | +10.139 pp |
| CLAHE_Gamma | 21.864% | +7.453 pp | 22.140% | +7.397 pp |
| Gamma_CLAHE_NLM | 18.816% | +4.406 pp | 19.116% | +4.373 pp |
| CLAHE | 18.158% | +3.748 pp | 18.503% | +3.760 pp |
| Gamma_NLM | 17.226% | +2.816 pp | 17.553% | +2.810 pp |
| NLM_Gamma | 15.392% | +0.981 pp | 15.728% | +0.985 pp |
| NLM_Gamma_CLAHE | 15.319% | +0.909 pp | 15.656% | +0.913 pp |
| Raw | 14.410% | +0.000 pp | 14.743% | +0.000 pp |
| NLM_CLAHE | 12.064% | -2.346 pp | 12.429% | -2.314 pp |
| CLAHE_NLM | 11.652% | -2.758 pp | 12.010% | -2.734 pp |
| NLM | 9.389% | -5.021 pp | 9.796% | -4.948 pp |

Mean absolute project/COCO gap: 0.324 pp; maximum: 0.407 pp.

## Visual sample provenance

The contact sheets use the first 10 IDs from `evaluation_ids.json`, in listed order (not random): 3379, 5299, 1380, 4135, 3329, 1670, 249, 4218, 5158, 1811. The same images are shown for Raw and Gamma for both detectors. GT boxes are green; the 25 highest-confidence predictions per image are red.

## Supporting files

- `ap_coco_crosscheck.csv` and `.json`: all 24 side-by-side AP checks and changes from Raw.
- `ap_coco_ranked.csv`: the supplementary ranking table.
- `saved_detection_caps.csv`: saved detection maxima versus caps for all 24 conditions.
- `yunet_box_diagnostics.json`: per-pipeline box counts and score summaries.
- `yunet_raw_gamma_clipped_ap.json`: clipping sensitivity results.
- `bootstrap_cache/`: verified per-image ranked TP/FP cache.
- `../verification_visuals/`: contact sheets and sample-selection README.
