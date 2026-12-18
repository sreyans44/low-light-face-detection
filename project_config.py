"""Shared project paths and detector baselines.

These values reproduce the current saved tuning runs; they are not claims of
optimal settings. Change them only as part of a recorded tuning comparison.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path.home() / "Downloads" / "DarkFace_Train_2021"
IMAGE_DIR = DATASET_ROOT / "image"
LABEL_DIR = DATASET_ROOT / "label"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TUNING_IDS_FILE = DATA_DIR / "tuning_ids.json"
EVALUATION_IDS_FILE = DATA_DIR / "evaluation_ids.json"
YUNET_MODEL = PROJECT_ROOT / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"

YUNET_CONFIDENCE_THRESHOLD = 0.001
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000

RETINAFACE_CONFIDENCE_THRESHOLD = 0.001
RETINAFACE_TOP_K = 15000
RETINAFACE_NMS_THRESHOLD = 0.4
RETINAFACE_KEEP_TOP_K = 10000
