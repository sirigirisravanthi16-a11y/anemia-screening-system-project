"""ROI handling for web inference.

The training data consists of dataset-provided palpebral conjunctival ROI PNGs
(alpha channel = manual mask). An arbitrary uploaded photo cannot be assumed to
contain that ROI, so the web service:

  OPTION A (primary): the user crops/selects the conjunctival region in the
  browser; the crop is treated as a full ROI image with the training "full
  mask" convention (mask = non-black pixels — exactly how the training loader
  v2_extract_features.load_roi treats an image without an alpha channel).

  OPTION B (optional assistance): a classical (non-neural) ROI suggestion —
  red-dominance color thresholding + morphology + largest connected component —
  offered to the user as a crop hint; the user can accept or adjust it.

This module VALIDATES the ROI (size, shape, pixel count) but never crops:
feature extraction (features.py) owns the training-order preprocess-then-crop.
No deep learning anywhere.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_ROI_PIXELS = 1500       # training loader rejects <500; be stricter online
MIN_DIM = 40                # minimum image side in px
MAX_SHAPE_RATIO = 12.0


def full_mask_for(rgb: np.ndarray) -> np.ndarray:
    """The training-time mask convention for alpha-less images:
    mask = every pixel where the image is not black (load_roi behavior)."""
    return np.any(rgb > 0, axis=2)


def resolve_mask(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Alpha-derived mask if given, else the training full-mask convention."""
    if mask is None:
        return full_mask_for(rgb)
    return mask


def suggest_roi_classical(rgb: np.ndarray) -> np.ndarray:
    """OPTION B: classical ROI suggestion (no neural nets).

    Red-dominance thresholding in HSV + morphological cleanup + largest
    connected component. This is a *hint* for the user's crop, never an
    automatic final decision.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red1 = cv2.inRange(hsv, (0, 60, 40), (12, 255, 255))
    red2 = cv2.inRange(hsv, (165, 60, 40), (179, 255, 255))
    m = cv2.bitwise_or(red1, red2)
    m = m | cv2.inRange(hsv, (0, 30, 60), (25, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return full_mask_for(rgb)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = lab == best
    if comp.sum() < MIN_ROI_PIXELS:
        return full_mask_for(rgb)
    comp = comp & np.any(rgb > 0, axis=2)
    return comp if comp.sum() >= MIN_ROI_PIXELS else full_mask_for(rgb)


def prepare_roi(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple:
    """Validate the ROI exactly like training's loader would (size, shape,
    pixel count). Returns (rgb, mask) UNcropped — cropping happens inside
    features.extract_features in the training order. Raises ValueError with a
    user-safe message when unsuitable."""
    if mask is None:
        mask = full_mask_for(rgb)
    n = int(mask.sum())
    if n < MIN_ROI_PIXELS:
        raise ValueError(
            "The selected region is too small. Please select a larger area of "
            "the inner eyelid (palpebral conjunctiva).")
    h, w = mask.shape
    if h < MIN_DIM or w < MIN_DIM:
        raise ValueError(
            "The image region is too small. Use a higher-resolution image.")
    ys, xs = np.where(mask)
    bw, bh = int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1
    if bw / bh > MAX_SHAPE_RATIO or bh / bw > MAX_SHAPE_RATIO:
        raise ValueError(
            "The selected region has an unusual shape. Please select a "
            "compact conjunctival region.")
    return rgb, mask
