"""Final fresh-process reproducibility check (V4 final_model.joblib).

Reloads results/final_model.joblib in this fresh process, recomputes pooled
development OOF predictions/metrics (same folds/seed), and requires:
  - bit-identical predictions across two runs inside this process (determinism)
  - metrics equal to the stored V2/V3 dev-OOF metrics
    (results/v3/dev_cv_results.csv row for experiment A / HistGB / none / k=0)
The locked 55-subject test set is NOT re-evaluated (reporting-only).

Writes results/FINAL_REPRODUCIBILITY.json (PASS/FAIL).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402


def run_once(bundle, table, cols, y, strat, groups):
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    oof = np.full(len(y), np.nan)
    for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                       random_state=SEED).split(X, strat, groups):
        pl = Pipeline([("sc", StandardScaler()),
                       ("clf", HistGradientBoostingClassifier(
                           max_depth=bundle["params"]["md"],
                           learning_rate=bundle["params"]["lr"],
                           max_leaf_nodes=bundle["params"]["mln"],
                           random_state=SEED))])
        pl.fit(X[tr], y[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
    return oof


def main() -> None:
    bundle = joblib.load(RESULTS_DIR / "final_model.joblib")
    thr = float(bundle["threshold"])
    cols = bundle["feature_cols"]

    dev, _ = vs.load_dev()
    table, base_cols, _ = v3x.load_merged(set(dev.patient_id))
    y, groups, strat = vs.aligned_arrays(table)

    oof_a = run_once(bundle, table, cols, y, strat, groups)
    oof_b = run_once(bundle, table, cols, y, strat, groups)
    deterministic = bool(np.array_equal(oof_a, oof_b))

    pred = (oof_a >= thr).astype(int)
    got = {
        "oof_accuracy": round(float(accuracy_score(y, pred)), 6),
        "oof_balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 6),
        "oof_precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "oof_recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "oof_f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "oof_f2": round(float(fbeta_score(y, pred, beta=2.0, zero_division=0)), 6),
        "oof_roc_auc": round(float(roc_auc_score(y, oof_a)), 6),
    }
    cv = pd.read_csv(RESULTS_DIR / "v3" / "dev_cv_results.csv")
    ref_row = cv[(cv.experiment == "A") & (cv.model == "HistGB") &
                 (cv.selector == "none") & (cv.k == 0)].iloc[0]
    want = {k: round(float(ref_row[k]), 6) for k in got}
    diffs = {k: {"recorded": want[k], "reproduced": got[k]}
             for k in want if got[k] != want[k]}

    out = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": ("final_model.joblib reloaded in a fresh process; pooled dev OOF "
                   "recomputed twice (determinism) and compared with the frozen "
                   "dev-CV metrics; locked test set NOT re-evaluated"),
        "deterministic_rerun": deterministic,
        "reproducibility": "PASS" if (deterministic and not diffs) else "FAIL",
        "differences": diffs,
        "reproduced_metrics": got,
        "threshold": thr, "n_features": len(cols),
    }
    (RESULTS_DIR / "FINAL_REPRODUCIBILITY.json").write_text(json.dumps(out, indent=2))
    print("FINAL REPRODUCIBILITY:", out["reproducibility"],
          "| deterministic:", deterministic)
    if out["reproducibility"] == "FAIL":
        print(json.dumps(diffs, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
