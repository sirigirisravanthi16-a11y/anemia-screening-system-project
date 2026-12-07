"""End-to-end web inference: image -> validation -> ROI -> 324 features ->
frozen HistGB -> frozen threshold -> screening output + QC + disclaimer.

Research screening prototype. The prediction is a model score compared to the
frozen research threshold — never a diagnosis and never a calibrated clinical
probability.
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import extract_features, feature_vector
from .model_loader import WebService as ModelService
from .quality import assess
from .roi import prepare_roi, resolve_mask

DISCLAIMER = ("This result is for research screening only. It does not diagnose "
              "or rule out anemia. Confirm with a qualified healthcare "
              "professional and laboratory hemoglobin testing.")

MAX_PIXELS = 40_000_000  # decompression protection (~40 MP)


def decode_image(data: bytes) -> tuple:
    """Safe decode: size caps + OpenCV decode to (rgb, mask|None).

    A dataset-style PNG with an alpha channel yields the training-time manual
    mask (alpha>0 & non-black) — exactly v2_extract_features.load_roi. A plain
    photo/crop without alpha yields mask=None and the caller applies the
    training 'full mask' convention (non-black pixels).
    Raises ValueError with a user-safe message on any problem."""
    if len(data) < 100:
        raise ValueError("The uploaded file appears to be empty or corrupted.")
    if len(data) > 15 * 1024 * 1024:
        raise ValueError("The image is too large (max 15 MB).")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(
            "The file could not be read as an image. Use PNG or JPEG.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        bgr, alpha = img[:, :, :3], img[:, :, 3]
        if alpha.dtype != np.uint8:
            alpha = cv2.normalize(alpha, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)
    elif img.shape[2] == 3:
        bgr, alpha = img, None
    else:
        raise ValueError("Unsupported number of image channels.")
    if bgr.dtype != np.uint8:
        if bgr.dtype == np.uint16:
            bgr = (bgr.astype(np.float64) / 257.0).astype(np.uint8)
        else:
            bgr = cv2.normalize(bgr, None, 0, 255,
                                cv2.NORM_MINMAX).astype(np.uint8)
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise ValueError("The image resolution is too high (max ~40 MP).")
    if img.shape[0] < 60 or img.shape[1] < 60:
        raise ValueError("The image resolution is too low (min 60x60 px).")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if alpha is not None:
        mask = (alpha > 0) & np.any(rgb > 0, axis=2)
        if mask.sum() == 0:
            mask = None
    else:
        mask = None
    return rgb, mask


def run_inference(rgb: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Full pipeline. Raises ValueError for user-fixable input problems."""
    svc = ModelService.get()

    rgb, mask = prepare_roi(rgb, resolve_mask(rgb, mask))
    feats, img_c, mask_c = extract_features(rgb, mask)  # training-order pipeline
    vec = feature_vector(feats, svc.feature_cols).reshape(1, -1)
    if vec.shape[1] != 324:
        raise RuntimeError("internal feature-count mismatch")  # fail safe

    prob = float(svc.pipeline.predict_proba(vec)[0, 1])
    pred = int(prob >= svc.threshold)
    qc = assess(rgb, mask, feats)

    if pred:
        headline = "ANEMIA SCREENING FLAGGED"
        explanation = (
            "The model identified visual characteristics in the uploaded image "
            "that are compatible with the anemia class used during research "
            "evaluation. This is NOT a diagnosis. A healthcare professional and "
            "a laboratory hemoglobin test are required for confirmation.")
    else:
        headline = "ANEMIA SCREENING NOT FLAGGED"
        explanation = (
            "The model did not classify the uploaded image above the research "
            "threshold. This does NOT rule out anemia. If you have symptoms or "
            "clinical concerns, consult a healthcare professional.")

    return {
        "status": "screening_result",
        "prediction": ("anemia_screening_positive" if pred
                       else "anemia_screening_negative"),
        "headline": headline,
        "probability": round(prob, 6),
        "probability_note": ("This is the model's prediction score, not a "
                             "clinically calibrated probability of disease."),
        "threshold": svc.threshold,
        "quality": qc,
        "model": {"name": "HistGradientBoosting", "feature_count": 324,
                  "version": "V3/V4 frozen",
                  "sha256": svc.model_sha256[:16]},
        "explanation": explanation,
        "disclaimer": DISCLAIMER,
    }
