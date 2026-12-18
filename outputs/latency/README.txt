CPU Latency Measurements

Hardware and software
- Computer: MacBook Air
- Chip: Apple M5
- Memory: 16 GB
- OS: macOS-26.6-arm64-arm-64bit
- Power state at start: Now drawing from 'AC Power'
 -InternalBattery-0 (id=22937699)	80%; AC attached; not charging present: true
- Python/OpenCV/torch/numpy/pandas: 3.11.18 / 5.1.0 / 2.15.0 / 2.4.6 / 3.1.2
- OpenCV threads: 10 (captured default, then explicitly set).
- PyTorch CPU threads: 4 (captured default, then explicitly set).

Settings
- Reproducibility: first 500 evaluation IDs × all 12 pipelines; 2 calls/pair, untimed.
- Preprocessing latency: first 20 evaluation IDs; 10 warmups/pipeline and 50 timed runs/image/pipeline; decoded once and held in memory.
- Detector latency: first 50 IDs for Raw and 20 Gamma images; 10 warmup inferences/input family and 3 timed runs/image.
- Image loading is excluded from all timed regions. Preprocessing time includes every operation inside centralized preprocess(), including color conversions.
- Detector time calls the RetinaFace collector's predict() and YuNet collector's setInputSize()/detect() path; includes detector preparation/forward/decode/NMS where those functions perform them. Gamma preparation occurs before timing.
- RetinaFace: CPU, confidence 0.001, top-K 15000, NMS 0.4, keep-top-K 10000.
- YuNet: CPU, confidence 0.001, NMS 0.3, top-K 5000.
- Total-cost table adds each pipeline's preprocessing median to the measured Raw detector median; the Gamma pipeline uses its measured Gamma detector median. These detector values are reference estimates and not per-pipeline detector measurements.
- In-memory reproducibility checks validate the current preprocessing implementation, not byte-for-byte identity with preprocessing outputs from historical evaluation runs.

Variance and repeat checks
- Rows with coefficient of variation >20%: 2.
  - preprocessing / Raw: CV 37.1%.
  - detector / YuNet Raw: CV 25.2%.
- Small-subset medians within 10%: 4/16.
  - preprocessing / Raw: 32.7% median change.
  - preprocessing / Gamma: 21.3% median change.
  - preprocessing / CLAHE: 19.3% median change.
  - preprocessing / NLM: 17.4% median change.
  - preprocessing / Gamma_NLM: 17.3% median change.
  - preprocessing / NLM_Gamma: 16.1% median change.
  - preprocessing / CLAHE_NLM: 17.3% median change.
  - preprocessing / NLM_CLAHE: 16.9% median change.
  - preprocessing / Gamma_CLAHE: 16.7% median change.
  - preprocessing / CLAHE_Gamma: 15.9% median change.
  - preprocessing / Gamma_CLAHE_NLM: 16.6% median change.
  - preprocessing / NLM_Gamma_CLAHE: 16.2% median change.

No accuracy evaluation was run. Existing project code and results were not modified.
