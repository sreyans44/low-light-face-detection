# Low-Light Face Detection: Preprocessing Order and Computational Cost

<img width="3265" height="1495" alt="image" src="https://github.com/user-attachments/assets/0f867bee-6a1c-4d93-b63c-a2985f98ed85" />


A research project investigating how lightweight image preprocessing
techniques and their ordering affect face detection accuracy and
computational cost under low-light conditions.

**Detectors:** RetinaFace ResNet-50 and YuNet\
**Dataset:** DARK FACE\
**Evaluation metric:** AP@0.5

## Overview

Face detection under low-light conditions is challenging because poor
illumination, reduced contrast, and image noise can negatively affect
detection performance.

This project investigates Gamma Correction, Contrast Limited Adaptive
Histogram Equalization (CLAHE), and Non-Local Means (NLM) denoising,
individually and in different sequences, using two face detection
models.

### Research questions

-   How do individual preprocessing techniques affect face detection
    performance?
-   Does the ordering of preprocessing operations influence detection
    accuracy?
-   How do preprocessing pipelines affect computational cost?
-   Are the observed effects consistent across different face detectors?

## Dataset

The experiments use the DARK FACE dataset, containing low-light images
with face bounding-box annotations.

  Property                 Description
  ------------------------ --------------
  Total images             6,000
  Image resolution         1080 × 720
  Tuning split             100 images
  Evaluation split         5,900 images
  Main evaluation subset   500 images

The main comparison uses a fixed subset of 500 evaluation images, with
the same image IDs across preprocessing conditions. Fixed split files
are available in `data/`.

**Note:** Dataset images and annotations are not included. Obtain the
dataset separately and comply with its original terms of use.

## Face detection models

  Detector     Architecture
  ------------ ---------------------------
  RetinaFace   ResNet-50 backbone
  YuNet        Lightweight face detector

## Preprocessing techniques

  -----------------------------------------------------------------------
  Technique               Description             Configuration
  ----------------------- ----------------------- -----------------------
  Gamma Correction        Nonlinear adjustment of γ = 1.5
                          image intensity         

  CLAHE                   Local contrast          LAB color space, L
                          enhancement             channel, clipLimit = 2,
                                                  tileGrid = (8, 8)

  NLM Denoising           Noise reduction while   h = 10, hColor = 10,
                          attempting to preserve  templateWindowSize = 7,
                          image details           searchWindowSize = 21
  -----------------------------------------------------------------------

### Experimental configurations

Twelve pipelines are evaluated:

-   Raw
-   Gamma
-   CLAHE
-   NLM
-   Gamma → NLM
-   NLM → Gamma
-   CLAHE → NLM
-   NLM → CLAHE
-   CLAHE → Gamma
-   Gamma → CLAHE
-   Gamma → CLAHE → NLM
-   NLM → Gamma → CLAHE

The experiments explicitly investigate operation ordering rather than
treating preprocessing combinations as unordered sets.

## Evaluation methodology

### Detection performance

The primary metric is Average Precision at an Intersection over Union
threshold of 0.5 (AP@0.5).

The custom evaluation implementation uses global confidence-based
prediction sorting, greedy one-to-one prediction-to-ground-truth
matching, an IoU threshold of 0.5, and precision-recall interpolation
with a precision envelope.

An independent `pycocotools` evaluation is also performed as an
evaluator cross-check at IoU 0.5.

### Statistical analysis

Paired bootstrap analysis is used to estimate uncertainty and compare
preprocessing conditions:

-   500 evaluation image IDs.
-   1,000 bootstrap resamples.
-   Identical sampled image IDs across compared conditions.

### Computational cost

The experiments measure preprocessing latency, detector inference
latency, and total pipeline computational cost.

### NLM sensitivity analysis

A separate sensitivity experiment investigates NLM strengths of h = 3,
5, and 10 using the tuning subset.

## Main results

AP@0.5 on the fixed 500-image evaluation subset:

  Preprocessing pipeline     RetinaFace   YuNet
  ------------------------ ------------ -------
  Raw                             27.50   14.41
  Gamma                           34.24   24.73
  CLAHE                           29.45   18.16
  NLM                             20.52    9.39
  Gamma → NLM                     27.64   17.23
  NLM → Gamma                     24.60   15.39
  CLAHE → NLM                     21.99   11.65
  NLM → CLAHE                     21.68   12.06
  CLAHE → Gamma                   32.51   21.86
  Gamma → CLAHE               **34.62**   24.64
  Gamma → CLAHE → NLM             28.24   18.82
  NLM → Gamma → CLAHE             23.40   15.32

### Key observations

1.  Gamma Correction improves AP@0.5 over the raw baseline for both
    detectors.
2.  Gamma → CLAHE achieves the highest AP@0.5 for RetinaFace among the
    evaluated configurations.
3.  Gamma alone achieves the highest AP@0.5 for YuNet, narrowly
    exceeding Gamma → CLAHE.
4.  NLM alone reduces detection performance relative to the raw baseline
    for both detectors.
5.  The ordering of preprocessing operations affects detection
    performance.
6.  NLM-based preprocessing introduces substantially higher
    computational overhead than Gamma Correction.

These observations are specific to the evaluated dataset, models,
configurations, and experimental subset. They should not be interpreted
as universal conclusions about low-light face detection.

## Repository structure

``` text
low-light-face-detection/
├── README.md
├── .gitignore
├── requirements.txt
├── project_config.py
├── data/
│   ├── evaluation_ids.json
│   └── tuning_ids.json
├── models/
│   └── yunet/
├── retinaface/
│   ├── data/
│   ├── layers/
│   ├── models/
│   ├── utils/
│   ├── curve/
│   └── widerface_evaluate/
├── outputs/
│   ├── bootstrap/
│   ├── latency/
│   ├── latency_v2/
│   ├── nlm_sensitivity/
│   ├── paper_results/
│   ├── saved_output_audit/
│   └── verification_visuals/
└── results/
    ├── preprocessing_benchmark.csv
    ├── preprocessing_comparison.png
    ├── preprocessing_visualizations/
    ├── retinaface_visual_check/
    └── yunet_visual_check/
```

## Installation

Clone the repository:

``` bash
git clone https://github.com/sreyans44/low-light-face-detection.git
cd low-light-face-detection
```

Create and activate a virtual environment:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

### Dataset configuration

Download the DARK FACE dataset separately. The current project
configuration expects it at:

``` text
~/Downloads/DarkFace_Train_2021
```

If the dataset is stored elsewhere, update the corresponding path in
`project_config.py`.

### Pretrained models

The RetinaFace ResNet-50 pretrained checkpoint is not included. Obtain
the appropriate checkpoint separately and configure its path before
running RetinaFace experiments.

The YuNet ONNX model is provided under `models/yunet/`, subject to its
applicable third-party license terms.

## Running experiments

Run project scripts from the repository root. The general workflow is:

1.  Validate dataset images and annotations.
2.  Use the fixed tuning and evaluation splits.
3.  Collect detector predictions.
4.  Evaluate saved predictions.
5.  Run preprocessing benchmarks.
6.  Measure preprocessing and detector latency.
7.  Perform bootstrap comparisons.
8.  Generate result tables and visualizations.

Refer to individual scripts and README files inside `outputs/` for
experiment-specific instructions.

## Results and reproducibility

The repository contains selected experimental artifacts, including
AP@0.5 results and confidence intervals, differences relative to the raw
baseline, preprocessing and detector latency measurements, NLM
sensitivity analysis, evaluator cross-check results, and selected
qualitative visualizations.

Large intermediate prediction files, pretrained RetinaFace weights, and
the original dataset are excluded to keep the repository manageable.
Fixed split IDs, experiment configurations, analysis scripts, and
selected results are retained to support reproducibility.

Results may vary depending on hardware, software versions, model
implementations, and execution environments.

## Limitations

-   The primary comparison uses a fixed subset of 500 evaluation images.
-   Only two face detectors are investigated.
-   Preprocessing configurations are fixed rather than comprehensively
    optimized.
-   Generalization to other low-light datasets has not been established.
-   The custom AP evaluator uses a specific evaluation protocol.
-   CPU latency measurements depend on the execution environment.

## Third-party acknowledgements

This project builds upon existing research and implementations:

-   **RetinaFace:** Deng et al., *RetinaFace: Single-stage Dense Face
    Localisation in the Wild*.
-   **YuNet:** *YuNet: A Tiny Millisecond-Level Face Detector*.
-   **DARK FACE:** The DARK FACE dataset and its associated research
    work.

Third-party code, model files, and datasets remain subject to their
respective licenses and terms of use. Refer to the corresponding
third-party license notices.


GitHub: [@sreyans44](https://github.com/sreyans44)

------------------------------------------------------------------------

*This repository contains an experimental research implementation and
its supporting results.*
