"""Inference pipeline tests: end-to-end on real dev images + invalid-image rejection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _one_dev_roi():
    import pandas as pd

    from v2_extract_features import load_roi

    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    dev = set(pd.read_csv(
        ROOT / "data" / "processed" / "splits" / "dev_split.csv")["patient_id"])
    rel = meta[meta.patient_id.isin(dev)]["roi_path_palpebral"].iloc[0]
    return load_roi(ROOT / "data" / "raw" / rel)


def _encode_png(rgb, alpha=None):
    import cv2

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if alpha is not None:
        bgra = np.dstack([bgr, alpha])
        ok, buf = cv2.imencode(".png", bgra)
    else:
        ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def test_end_to_end_screening_result():
    from inference.predictor import run_inference

    rgb, mask = _one_dev_roi()
    out = run_inference(rgb, mask=mask)
    assert out["status"] == "screening_result"
    assert out["prediction"] in ("anemia_screening_positive",
                                 "anemia_screening_negative")
    assert 0.0 <= out["probability"] <= 1.0
    assert out["threshold"] == 0.5
    assert out["model"]["feature_count"] == 324
    # decision must equal probability>=threshold
    expect = ("anemia_screening_positive" if out["probability"] >= 0.5
              else "anemia_screening_negative")
    assert out["prediction"] == expect
    assert "research screening" in out["disclaimer"].lower()


def test_result_without_mask_uses_full_mask_convention():
    from inference.predictor import run_inference
    from inference.roi import full_mask_for

    rgb, _ = _one_dev_roi()
    out = run_inference(rgb, mask=None)  # browser-crop equivalent
    assert out["status"] == "screening_result"
    assert full_mask_for(rgb).sum() > 1500


def test_quality_block_structure():
    from inference.predictor import run_inference

    rgb, mask = _one_dev_roi()
    q = run_inference(rgb, mask=mask)["quality"]
    assert q["status"] in ("good", "acceptable_with_warnings", "poor")
    assert 0.0 <= q["score"] <= 1.0
    assert len(q["checks"]) >= 5
    assert isinstance(q["warnings"], list)


def test_alpha_png_roundtrip_identical_score():
    """A dataset-style alpha PNG through decode_image must give the same
    score as calling run_inference with the loader's own mask."""
    from inference.predictor import decode_image, run_inference
    from v2_extract_features import load_roi

    rgb, mask = _one_dev_roi()
    alpha = (mask * 255).astype(np.uint8)
    data = _encode_png(rgb, alpha)
    rgb2, mask2 = decode_image(data)
    a = run_inference(rgb2, mask=mask2)
    b = run_inference(rgb, mask=mask)
    assert a["probability"] == b["probability"]
    assert a["prediction"] == b["prediction"]


def test_invalid_images_rejected():
    from inference.predictor import decode_image

    with pytest.raises(ValueError):
        decode_image(b"not an image at all" * 10)
    with pytest.raises(ValueError):
        decode_image(b"\x00" * 50)  # too small


def test_tiny_roi_rejected():
    """Both layers must reject: decode (too low res) and ROI gate (too few
    valid pixels)."""
    import cv2
    import numpy as np

    from inference.predictor import decode_image, run_inference

    rgb, _ = _one_dev_roi()
    # (a) below decode's 60x60 minimum
    ok, buf = cv2_encode(rgb[:30, :30])
    with pytest.raises(ValueError):
        decode_image(buf.tobytes())
    # (b) 60x60 canvas but only a 20x20 non-black patch -> 400 px < MIN_ROI_PIXELS
    tiny = np.zeros((60, 60, 3), np.uint8)
    tiny[10:30, 10:30] = rgb[0:20, 0:20]
    ok2, buf2 = cv2_encode(tiny)
    rgb2, mask2 = decode_image(buf2.tobytes())
    with pytest.raises(ValueError):
        run_inference(rgb2, mask2)
    assert cv2 is not None and np is not None


def cv2_encode(rgb):
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return ok, buf
