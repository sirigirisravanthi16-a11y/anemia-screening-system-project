"""Frozen feature extraction for web inference — reuses the TRAINING code.

The 324 features must be identical to training. This module mirrors
v2_extract_features.build_combo *exactly*, in the same order:

    1. apply_preprocess(rgb_full, "clahe23")     <- preprocessing on FULL image
    2. bbox-crop image+mask (margin 1 px)        <- identical crop arithmetic
    3. lbp_hist_for(img_c, mask_c)
    4. extract_cropped(img_c, mask_c, hist)

CLAHE is tile-based, so preprocessing before cropping (training order) and
cropping before preprocessing are NOT equivalent — this module therefore never
pre-crops. Nothing is re-implemented or approximated: every numeric step calls
the training functions themselves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v2_extract_features as v2x  # noqa: E402  (training implementation)

PREPROC = "clahe23"  # frozen V2/V3/FINAL configuration


def bbox_crop(rgb: np.ndarray, mask: np.ndarray, margin: int = 1) -> tuple:
    """Identical crop arithmetic to build_combo (margin 1 px for GLCM offsets)."""
    ys, xs = np.where(mask)
    h, w = rgb.shape[:2]
    y0, y1 = max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, h)
    x0, x1 = max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, w)
    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def extract_features(rgb: np.ndarray, mask: np.ndarray) -> tuple:
    """Return (324-feature dict, cropped_rgb, cropped_mask).

    `rgb`/`mask` must be the FULL roi image and its boolean mask (training
    order: preprocess full -> crop). Raises ValueError when the mask is empty.
    """
    if mask.sum() == 0:
        raise ValueError("empty mask")
    img = v2x.apply_preprocess(rgb, PREPROC)          # 1. preprocess FULL image
    img_c, mask_c = bbox_crop(img, mask)              # 2. bbox crop (margin 1)
    hist = v2x.lbp_hist_for(img_c, mask_c)            # 3. LBP histogram
    feats = v2x.extract_cropped(img_c, mask_c, hist)  # 4. 324 handcrafted feats
    return feats, img_c, mask_c


def feature_vector(feats: dict, feature_cols: list) -> np.ndarray:
    """Ordered vector in the model's training column order; NaN/inf -> 0
    (identical to the training-time nan_to_num handling in v4_final.py)."""
    vals = [feats.get(c, np.nan) for c in feature_cols]
    v = np.asarray(vals, dtype=np.float64)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
