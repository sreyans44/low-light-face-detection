CPU Latency Follow-up (v2)

Hardware and power
- Computer: MacBook Air; chip: Apple M5; memory: 16 GB; OS: macOS-26.6-arm64-arm-64bit.
- Power/battery: Now drawing from 'AC Power';  -InternalBattery-0 (id=22937699)	80%; AC attached; not charging present: true
- Low Power Mode: off (lowpowermode         0).

Software/thread settings
- Python 3.11.18; OpenCV 5.1.0; PyTorch 2.15.0; NumPy 2.4.6; pandas 3.1.2.
- OpenCV parallel framework: Parallel framework:            GCD; this GCD build does not support positive cv2.setNumThreads values, so getNumThreads remains 10 for requests 1, 4, and 10. The tested setNumThreads(0) configuration reports 1 and was 3.55x slower on the quick NLM check.
- Detector sessions: OpenCV threads set and confirmed at 10; PyTorch CPU threads set and confirmed at 4; device explicitly CPU.
- Detector timing remains OpenCV 10 / PyTorch 4 threads; Part 2 varies preprocessing only.
- RetinaFace uses the collector's `predict()` function and configured CPU ResNet50 model. YuNet uses the collector's `FaceDetectorYN` configuration, `setInputSize()`, and `detect()` path.
- Detector settings: RetinaFace confidence=0.001, top-K=15000, NMS=0.4, keep-top-K=10000; YuNet confidence=0.001, NMS=0.3, top-K=5000.

Part 1: detector latency across all pipelines
- First 20 evaluation images were decoded once; all 12 pipeline outputs were prepared once and retained in memory before timing.
- Each session used 10 warmups per pipeline and 3 timed runs per image/pipeline; pipeline orders were shuffled with a fixed seed and saved.
- A 180-second pause separated the two full sessions.
- Part 1 total runtime including the pause: 10.75 minutes; preprocessing cache creation: 21.39 seconds; session runtimes: {'1': 221.42152745899512, '2': 221.53104625002015} seconds.

Part 2: preprocessing thread and drift check
- Quick NLM test, default: median 0.1491 s; cv2.getNumThreads() reported 10.
- Quick NLM test, sequential (setNumThreads(0)): median 0.5292 s; cv2.getNumThreads() reported 1.
- setNumThreads(0)/default median ratio: 3.55x; interpretation: sequential candidate.
- Three sequential NLM calls averaged 0.5289 s; estimated trimmed Part 2 elapsed time including pauses: 7.24 min.
- Trimmed workload: first 5 evaluation IDs; pipelines Raw, Gamma, CLAHE, NLM; 5 warmups and 10 timed repeats per image, shuffled round-robin.
- Part 2 total runtime including pauses: 7.26 minutes.
- default (getNumThreads=[10]): every selected pipeline's repeat change within 10% = True (4/4).
- sequential (setNumThreads(0)) (getNumThreads=[1]): every selected pipeline's repeat change within 10% = True (4/4).
- Part 2 run times by session: [{'configuration': 'default', 'threads_requested': 'default', 'threads_actual_reported': 10, 'session': 1, 'started_at': '2026-12-07T19:48:30+05:30', 'elapsed_seconds': 8.414430667005945}, {'configuration': 'default', 'threads_requested': 'default', 'threads_actual_reported': 10, 'session': 2, 'started_at': '2026-12-07T19:51:39+05:30', 'elapsed_seconds': 8.378667625016533}, {'configuration': 'sequential (setNumThreads(0))', 'threads_requested': 'setNumThreads(0)', 'threads_actual_reported': 1, 'session': 1, 'started_at': '2026-12-07T19:51:47+05:30', 'elapsed_seconds': 29.49266141600674}, {'configuration': 'sequential (setNumThreads(0))', 'threads_requested': 'setNumThreads(0)', 'threads_actual_reported': 1, 'session': 2, 'started_at': '2026-12-07T19:55:17+05:30', 'elapsed_seconds': 29.382265000022016}].

Part 3: current inference compared with saved detections
- Compared 120 detector/pipeline/image rows (first five IDs). No tolerance was assumed.
- Part 3 runtime: 0.71 minutes.
- Maximum count difference: 0; maximum top-10 score difference: 0; maximum top-10 box-coordinate difference: 0.

Rows with coefficient of variation above 20%
- detector YuNet / Raw / session 1: 21.5%
- detector YuNet / Raw / session 2: 21.1%
- preprocessing Raw / sequential (setNumThreads(0)) / session 1: 20.1%

No accuracy evaluation or bootstrap was run. Existing project code and results were not modified.
