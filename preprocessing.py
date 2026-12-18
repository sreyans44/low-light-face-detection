
import cv2
import numpy as np


# --------------------------------------------------
# Enhancement operations
# --------------------------------------------------

def gamma_correction(image, gamma=1.5):
    """Apply gamma correction using a lookup table."""

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    lut = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ], dtype=np.uint8)

    return cv2.LUT(image, lut)


def apply_clahe(image):
    """Apply CLAHE to the LAB luminance channel."""

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_nlm(image):
    """Apply colored Non-Local Means denoising."""

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        10,
        10,
        7,
        21
    )


# --------------------------------------------------
# Pipeline definitions
# --------------------------------------------------

PIPELINES = {
    "Raw": lambda img: img.copy(),

    "Gamma": lambda img: gamma_correction(img),

    "CLAHE": lambda img: apply_clahe(img),

    "NLM": lambda img: apply_nlm(img),

    "Gamma_NLM": lambda img: apply_nlm(
        gamma_correction(img)
    ),

    "NLM_Gamma": lambda img: gamma_correction(
        apply_nlm(img)
    ),

    "CLAHE_NLM": lambda img: apply_nlm(
        apply_clahe(img)
    ),

    "NLM_CLAHE": lambda img: apply_clahe(
        apply_nlm(img)
    ),

    "Gamma_CLAHE": lambda img: apply_clahe(
        gamma_correction(img)
    ),

    "CLAHE_Gamma": lambda img: gamma_correction(
        apply_clahe(img)
    ),

    "Gamma_CLAHE_NLM": lambda img: apply_nlm(
        apply_clahe(
            gamma_correction(img)
        )
    ),

    "NLM_Gamma_CLAHE": lambda img: apply_clahe(
        gamma_correction(
            apply_nlm(img)
        )
    ),
}


# --------------------------------------------------
# Public interface
# --------------------------------------------------

AVAILABLE_PIPELINES = tuple(PIPELINES.keys())


def preprocess(image, pipeline_name):
    """
    Apply a selected preprocessing pipeline.

    Args:
        image: BGR uint8 image loaded using OpenCV.
        pipeline_name: One of AVAILABLE_PIPELINES.

    Returns:
        Processed BGR uint8 image.
    """

    if image is None:
        raise ValueError("Input image is None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.dtype != np.uint8:
        raise TypeError("Input image must have dtype uint8.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Input image has zero dimensions.")

    if pipeline_name not in PIPELINES:
        raise ValueError(
            f"Unknown pipeline: {pipeline_name}. "
            f"Available pipelines: {AVAILABLE_PIPELINES}"
        )

    processed = PIPELINES[pipeline_name](image)

    if processed.shape != image.shape:
        raise RuntimeError("Preprocessing changed image dimensions.")

    if processed.dtype != image.dtype:
        raise RuntimeError("Preprocessing changed image dtype.")

    return processed
