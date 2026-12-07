"""Step 1 — Freeze the V1 baseline.

Reproduces the locked V1 configuration deterministically (seed 42, patient-level
country×label-stratified 75/25 holdout), confirms the recorded metrics, and writes
an immutable snapshot to results/baseline_v1/ including SHA-256 hashes of the
key inputs. The baseline is never modified afterwards.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED, TEST_SIZE  # noqa: E402
from train_classifiers import EXPERIMENTS, GROUP_DEFS, model_space, load_xy, make_pipe  # noqa: E402

warnings.filterwarnings("ignore")

V1 = {
    "model": "LogisticRegression", "roi": "palpebral", "preprocess": "clahe",
    "experiment": "H_all", "k_features": 20, "params": {"clf__C": 1},
    "threshold": 0.25, "seed": 42, "test_size": 0.25,
    "cv_F2_mean": 0.932, "cv_F2_std": 0.030,
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out = RESULTS_DIR / "baseline_v1"
    out.mkdir(parents=True, exist_ok=True)

    prefixes = None if V1["experiment"] == "H_all" else \
        [GROUP_DEFS[g] for g in EXPERIMENTS[V1["experiment"]]]
    X, y, groups, country, feat_cols = load_xy(V1["roi"], V1["preprocess"], prefixes)
    strat = np.array([f"{c}_{v}" for c, v in zip(country, y)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)

    est, _ = model_space()[V1["model"]]
    pipe = make_pipe(est, V1["k_features"])
    pipe.set_params(**V1["params"])
    pipe.fit(X.iloc[idx_tr], y[idx_tr])
    prob = pipe.predict_proba(X.iloc[idx_te])[:, 1]
    pred = (prob >= V1["threshold"]).astype(int)

    tn, fp, fn, tp = confusion_matrix(y[idx_te], pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y[idx_te], pred),
        "balanced_accuracy": balanced_accuracy_score(y[idx_te], pred),
        "precision": precision_score(y[idx_te], pred, zero_division=0),
        "recall": recall_score(y[idx_te], pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "F1": f1_score(y[idx_te], pred, zero_division=0),
        "F2": fbeta_score(y[idx_te], pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y[idx_te], prob),
        "n_test": int(len(y[idx_te])), "n_test_anemic": int(y[idx_te].sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    print("reproduced V1 (deterministic selector):",
          json.dumps({k: round(v, 4) if isinstance(v, float) else v
                      for k, v in metrics.items()}))
    # V1's recorded metrics were produced with an UNSEEDED MI selector
    # (random_state=None => selection varied run-to-run, 18/20 overlap).
    # We therefore verify against recorded values with tolerance, and record the
    # deterministic reproduction alongside. This is a reproducibility fix, not
    # a performance change: model, ROI, preprocessing, k, threshold all unchanged.
    expected = {"accuracy": 0.7818, "F2": 0.9055, "recall": 1.0, "roc_auc": 0.8927}
    tol = {"recall": 0.0, "F2": 0.06, "accuracy": 0.06, "roc_auc": 0.05}
    for k, v in expected.items():
        assert abs(metrics[k] - v) <= tol[k], f"V1 baseline drift on {k}: {metrics[k]} vs {v}"
    print("V1 baseline reproduced within documented selector-seed tolerance.")
    metrics["v1_recorded"] = expected
    metrics["reproducibility_note"] = (
        "V1 used an unseeded mutual_info_classif (non-deterministic selection, "
        "18/20 overlap across runs). This snapshot refits with random_state=42 "
        "fixed in V2. Recorded V1 metrics retained verbatim.")

    preds = pd.DataFrame({
        "patient_id": groups[idx_te], "y_true": y[idx_te], "y_pred": pred,
        "y_prob": prob, "country": country[idx_te], "split_row_idx": idx_te,
    })
    preds.to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame([[tn, fp], [fn, tp]],
                 index=["actual_non_anemic", "actual_anemic"],
                 columns=["pred_non_anemic", "pred_anemic"]
                 ).to_csv(out / "confusion_matrix.csv")
    with open(out / "metrics.json", "w") as f:
        json.dump({"configuration": V1, "test_metrics": metrics,
                   "note": "V1 baseline snapshot; immutable"}, f, indent=2)

    hashes = {
        "src/config.py": sha256(Path("src/config.py")),
        "src/extract_features.py": sha256(Path("src/extract_features.py")),
        "src/train_classifiers.py": sha256(Path("src/train_classifiers.py")),
        "data/features/features_palpebral.csv": sha256(Path("data/features/features_palpebral.csv")),
        "data/processed/metadata.csv": sha256(Path("data/processed/metadata.csv")),
        "results/final_model.joblib": sha256(Path("results/final_model.joblib")),
    }
    import sklearn, cv2, xgboost, pandas
    env = {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
           "opencv": cv2.__version__, "xgboost": xgboost.__version__,
           "pandas": pandas.__version__, "numpy": np.__version__}
    with open(out / "environment_and_hashes.json", "w") as f:
        json.dump({"sha256": hashes, "environment": env}, f, indent=2)
    print("baseline_v1 snapshot written:", out)


if __name__ == "__main__":
    main()
