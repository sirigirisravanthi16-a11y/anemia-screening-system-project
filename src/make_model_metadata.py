"""Generate results/web_inference/model_metadata.json (step 23) and verify
the recorded sha256/feature schema against the frozen bundle."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402

from inference.model_loader import META_PATH, MODEL_PATH, sha256_file  # noqa: E402


def feature_schema_hash(feature_cols: list) -> str:
    h = hashlib.sha256()
    for c in feature_cols:
        h.update(c.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    meta = {
        "model_name": "HistGradientBoosting",
        "model_version": "V3/V4 frozen",
        "model_status": "frozen_research_model",
        "research_status": "research screening prototype — NOT a diagnostic "
                           "system and NOT a medical device",
        "feature_count": len(bundle["feature_cols"]),
        "feature_schema_hash": feature_schema_hash(bundle["feature_cols"]),
        "model_sha256": sha256_file(MODEL_PATH),
        "model_artifact": "results/final_model.joblib",
        "preprocessing_version": "clahe23 (v2_extract_features.apply_preprocess)",
        "roi_version": "palpebral conjunctival ROI; training alpha mask or "
                       "user-confirmed crop (full-mask convention)",
        "threshold": float(bundle["threshold"]),
        "model_params": bundle.get("params", {}),
        "training_commit": "337d0a7 (research closure commit)",
        "training_dataset": "EYES-DEFY-ANEMIA, 217 usable subjects; dev 162 / "
                            "locked test 55 (reporting-only)",
        "training_seed": 42,
        "official_locked_test_metrics": {
            "n_subjects": 55, "accuracy": 0.8364, "sensitivity": 0.8696,
            "specificity": 0.8125, "f1": 0.8163, "f2": 0.8475,
            "roc_auc": 0.9226, "tp": 20, "tn": 26, "fp": 6, "fn": 3,
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2))

    # verify the just-written metadata against a fresh load
    from inference.model_loader import load_bundle
    b = load_bundle()
    assert b["meta"]["model_sha256"] == b["model_sha256"], "sha mismatch"
    print(f"model_metadata.json written; sha256 verified "
          f"({meta['model_sha256'][:16]}…), {meta['feature_count']} features")


if __name__ == "__main__":
    main()
