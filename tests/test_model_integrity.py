"""Tests 1–2: model loading + integrity (frozen model, feature schema, no training)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_model_loads_and_is_histgb():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from inference.model_loader import load_bundle

    m = load_bundle()
    pipe = m["pipeline"]
    assert type(pipe).__name__ == "Pipeline"
    assert isinstance(pipe.named_steps["clf"], HistGradientBoostingClassifier)
    assert m["model_name"] == "HistGB"
    assert abs(float(m["threshold"]) - 0.15) < 1e-9


def test_model_bundle_schema_and_hash():
    from inference.model_loader import EXPECTED_FEATURE_COUNT, sha256_file, load_bundle, MODEL_PATH

    b = load_bundle()
    assert len(b["feature_cols"]) == EXPECTED_FEATURE_COUNT == 324
    assert b["model_sha256"] == sha256_file(MODEL_PATH)
    # frozen hyperparameters (bundle stores short keys: lr/md/mln)
    p = b["params"]
    assert p.get("lr") == 0.1
    assert p.get("mln") == 15


def test_no_feature_names_drift_vs_training_table():
    import pandas as pd

    from inference.model_loader import load_bundle

    train = pd.read_csv(ROOT / "data" / "features" /
                        "v2_features_palpebral__full__clahe23.csv")
    meta = {"patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
            "roi_kind", "mask_variant", "preprocess"}
    cols = [c for c in train.columns if c not in meta]
    assert list(load_bundle()["feature_cols"]) == cols


def test_metadata_json_present_and_frozen_status():
    import json

    from inference.model_loader import META_PATH

    meta = json.loads(META_PATH.read_text())
    assert meta["model_status"] == "frozen_research_model"
    assert meta["feature_count"] == 324
    assert meta["threshold"] == 0.15
