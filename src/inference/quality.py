"""Research quality-control (V4-derived) for web inference.

Reports quality status and human-readable warnings. These are RESEARCH
indicators derived from the V4 study — NOT a validated clinical safety
mechanism; low quality yields a warning and a recapture recommendation, but the
frozen screening prediction is still computed and shown (clearly labeled).
"""
from __future__ import annotations

import numpy as np

BLUR_LOW = 100.0        # blur_lapvar below this -> warning (dataset-typical values are O(100)+)
BRIGHT_LO = 40.0
BRIGHT_HI = 230.0
CONTRAST_LO = 15.0
SAT_LO = 15.0


def assess(rgb_roi: np.ndarray, mask_roi: np.ndarray, feats: dict) -> dict:
    px = rgb_roi[mask_roi].astype(np.float64)
    gray = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]

    checks = []
    checks.append({"check": "ROI detected", "ok": True, "detail": "user-confirmed region"})
    checks.append({"check": "Sufficient ROI area",
                   "ok": int(mask_roi.sum()) >= 1500,
                   "detail": f"{int(mask_roi.sum())} valid pixels"})
    blur = float(feats.get("blur_lapvar", 0.0))
    checks.append({"check": "Acceptable sharpness", "ok": blur >= BLUR_LOW,
                   "detail": f"sharpness score {blur:.0f}"})
    bright = float(np.mean(gray))
    checks.append({"check": "Suitable brightness",
                   "ok": BRIGHT_LO <= bright <= BRIGHT_HI,
                   "detail": f"mean brightness {bright:.0f}/255"})
    contrast = float(np.std(gray))
    checks.append({"check": "Sufficient contrast", "ok": contrast >= CONTRAST_LO,
                   "detail": f"contrast {contrast:.0f}"})
    sat = float(feats.get("q_saturation_mean", np.nan)) \
        if not np.isnan(feats.get("q_saturation_mean", np.nan)) else \
        float(np.mean(cv_sat(rgb_roi, mask_roi)))
    checks.append({"check": "Sufficient colour signal", "ok": sat >= SAT_LO,
                   "detail": f"saturation {sat:.0f}/255"})

    warnings = [f"{c['check']}: {c['detail']}" for c in checks if not c["ok"]]
    n_ok = sum(1 for c in checks if c["ok"])
    if n_ok == len(checks):
        status = "good"
    elif n_ok >= len(checks) - 2:
        status = "acceptable_with_warnings"
    else:
        status = "poor"
    score = round(n_ok / len(checks), 2)
    return {"status": status, "score": score, "checks": checks,
            "warnings": warnings}


def cv_sat(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hsv[:, :, 1][mask]
