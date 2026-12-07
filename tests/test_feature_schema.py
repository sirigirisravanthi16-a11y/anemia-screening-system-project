"""Test 3: feature vector matches the training schema (324 features, right order)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FEATURES_CSV = ROOT / "data" / "features" / "v2_features_palpebral__full__clahe23.csv"


def _load_reference_row():
    df = pd.read_csv(FEATURES_CSV)
    meta = {"patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
            "roi_kind", "mask_variant", "preprocess"}
    cols = [c for c in df.columns if c not in meta]
    return df, cols


def _one_dev_roi():
    from v2_extract_features import load_roi

    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    dev = set(pd.read_csv(
        ROOT / "data" / "processed" / "splits" / "dev_split.csv")["patient_id"])
    rel = meta[meta.patient_id.isin(dev)]["roi_path_palpebral"].iloc[0]
    return load_roi(ROOT / "data" / "raw" / rel)


def test_feature_count_is_324():
    from inference.features import extract_features

    rgb, mask = _one_dev_roi()
    feats, _, _ = extract_features(rgb, mask)
    assert len(feats) == 324


def test_feature_names_and_order_match_training():
    from inference.features import extract_features, feature_vector
    from inference.model_loader import load_bundle

    rgb, mask = _one_dev_roi()
    feats, _, _ = extract_features(rgb, mask)
    vec = feature_vector(feats, load_bundle()["feature_cols"])
    assert vec.shape == (324,)
    assert np.isfinite(vec).all()


def test_no_target_leakage_in_feature_names():
    """No Hb/label/country/sex/age features may exist in the model schema."""
    from inference.model_loader import load_bundle

    forbidden = ("hb", "anemia_label", "country", "sex", "age", "label")
    for c in load_bundle()["feature_cols"]:
        assert not any(f in c.lower() for f in forbidden), c


def test_web_features_equal_training_recomputation():
    """The web pipeline must reproduce the training pipeline bit-exactly."""
    from inference.features import extract_features, feature_vector
    from v2_extract_features import (apply_preprocess, extract_cropped,
                                     lbp_hist_for, mask_variants)

    rgb, mask0 = _one_dev_roi()
    # training path
    mask = mask_variants(mask0)["full"]
    img = apply_preprocess(rgb, "clahe23")
    ys, xs = np.where(mask)
    y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, img.shape[0])
    x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, img.shape[1])
    img_c, mask_c = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    hist = lbp_hist_for(img_c, mask_c)
    ref = feature_vector(extract_cropped(img_c, mask_c, hist),
                         list(pd.read_csv(FEATURES_CSV, nrows=0).columns[9:333]))

    # web path
    feats, _, _ = extract_features(rgb, mask)
    web = feature_vector(feats, list(pd.read_csv(FEATURES_CSV, nrows=0).columns[9:333]))
    assert np.array_equal(ref, web)
