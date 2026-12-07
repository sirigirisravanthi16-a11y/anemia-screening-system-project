"""V3 step — fresh-process reproducibility check (mirrors v2_repro_check.py).

Loads results/final_v3_model.joblib in a fresh Python process, reruns inference
on the locked 55-subject test set, and requires identical predictions/metrics
vs results/final_v3_test_results.json.
Writes results/final_v3_reproducibility.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, precision_score, recall_score,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402


def main() -> None:
    bundle = joblib.load(RESULTS_DIR / "final_v3_model.joblib")
    lock = bundle["locked_config"]
    thr = float(bundle["threshold"])
    feat_cols = bundle["feature_cols"]

    test = pd.read_csv(vs.TEST_CSV) if False else None
    import pandas as pd
    test = pd.read_csv(vs.TEST_CSV)
    test_ids = set(test.patient_id)
    ttable = pd.read_csv(vs.FEATURES_DIR /
                         f"v2_features_{v3x.ROI}__{v3x.MASK}__{v3x.PREP}.csv")
    v3f = pd.read_csv(vs.FEATURES_DIR / "v3_quality_spatial_features.csv")
    ttable = ttable.merge(v3f[["patient_id"] + v3x.QUALITY + v3x.MASKQ + v3x.SPATIAL],
                          on="patient_id", how="left")
    ttable = ttable[ttable.patient_id.isin(test_ids) & ttable.anemia_label.notna()]
    ttable = ttable.reset_index(drop=True)
    ty = ttable["anemia_label"].values.astype(int)
    X = np.nan_to_num(ttable[feat_cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)

    prob = bundle["pipeline"].predict_proba(X)[:, 1]
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(ty, pred, labels=[0, 1]).ravel()
    got = {
        "accuracy": round(float(accuracy_score(ty, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(ty, pred)), 6),
        "precision": round(float(precision_score(ty, pred, zero_division=0)), 6),
        "recall_sensitivity": round(float(recall_score(ty, pred, zero_division=0)), 6),
        "specificity": round(float(tn / (tn + fp)), 6),
        "f1": round(float(f1_score(ty, pred, zero_division=0)), 6),
        "f2": round(float(fbeta_score(ty, pred, beta=2.0, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(ty, prob)), 6),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "correct": int((pred == ty).sum()),
    }

    ref = json.loads((RESULTS_DIR / "final_v3_test_results.json").read_text())
    want = {"accuracy": ref["test_metrics"]["accuracy"],
            "balanced_accuracy": ref["test_metrics"]["balanced_accuracy"],
            "precision": ref["test_metrics"]["precision"],
            "recall_sensitivity": ref["test_metrics"]["recall_sensitivity"],
            "specificity": ref["test_metrics"]["specificity"],
            "f1": ref["test_metrics"]["f1"],
            "f2": ref["test_metrics"]["f2"],
            "roc_auc": ref["test_metrics"]["roc_auc"],
            "confusion_matrix": ref["confusion_matrix"],
            "correct": ref["counts"]["correct"]}
    diffs = {k: {"recorded": want[k], "reproduced": got[k]}
             for k in want if got[k] != want[k]}
    out = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": ("final_v3_model.joblib loaded in a fresh Python process; "
                   "inference rerun on the same 55 locked test subjects"),
        "reproducibility": "PASS" if not diffs else "FAIL",
        "differences": diffs,
        "reproduced_metrics": got,
    }
    (RESULTS_DIR / "final_v3_reproducibility.json").write_text(json.dumps(out, indent=2))
    print("REPRODUCIBILITY (V3):", out["reproducibility"])
    if diffs:
        print(json.dumps(diffs, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
