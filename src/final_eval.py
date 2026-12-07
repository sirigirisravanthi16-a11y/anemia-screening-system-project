"""One-shot final evaluation of the CV-locked configuration on the untouched test set.

Protocol:
- Rebuild the winning pipeline exactly as locked in results/lock.json.
- Choose the decision threshold from out-of-fold (OOF) predictions on the
  TRAINING partition only, then lock it.
- Fit the pipeline on the full training partition; evaluate exactly once on test.
- No test-derived information feeds back into any choice.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED, TEST_SIZE  # noqa: E402
from train_classifiers import (F2, EXPERIMENTS, GROUP_DEFS, model_space,  # noqa: E402
                               load_xy, make_pipe, optimize_threshold)

warnings.filterwarnings("ignore")


def main() -> None:
    with open(RESULTS_DIR / "lock.json") as f:
        lock = json.load(f)
    print("locked config:", lock["model"], lock["roi"], lock["preprocess"],
          lock["experiment"], "k =", lock["k_features"])

    prefixes = None if lock["experiment"] == "H_all" else \
        [GROUP_DEFS[g] for g in EXPERIMENTS[lock["experiment"]]]
    X, y, groups, country, feat_cols = load_xy(lock["roi"], lock["preprocess"], prefixes)
    strat = np.array([f"{c}_{v}" for c, v in zip(country, y)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)
    Xtr, Xte = X.iloc[idx_tr], X.iloc[idx_te]
    ytr, yte = y[idx_tr], y[idx_te]
    gtr = groups[idx_tr]
    print(f"train n={len(ytr)} (anemic={ytr.sum()}), test n={len(yte)} (anemic={yte.sum()})")

    est, _ = model_space()[lock["model"]]
    k = None if lock["k_features"] == "all" else int(lock["k_features"])

    # ---- threshold from OOF predictions on training data only ----
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(ytr))
    for tr, va in sgkf.split(Xtr, ytr, gtr):
        pipe = make_pipe(clone(est), k)
        pipe.set_params(**json.loads(lock["params"]))
        pipe.fit(Xtr.iloc[tr], ytr[tr])
        oof[va] = pipe.predict_proba(Xtr.iloc[va])[:, 1]
    thr = optimize_threshold(ytr, oof)
    print(f"OOF threshold (train-only): {thr:.2f} | OOF F2: {F2(ytr, (oof >= thr).astype(int)):.4f}")

    # ---- final fit on full training partition ----
    final = make_pipe(clone(est), k)
    final.set_params(**json.loads(lock["params"]))
    final.fit(Xtr, ytr)

    # ---- single evaluation on the untouched test set ----
    prob = final.predict_proba(Xte)[:, 1]
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    test_metrics = {
        "F2": F2(yte, pred), "F1": f1_score(yte, pred, zero_division=0),
        "accuracy": accuracy_score(yte, pred),
        "balanced_accuracy": balanced_accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "specificity": tn / (tn + fp), "roc_auc": roc_auc_score(yte, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": thr,
        "n_test": len(yte), "n_test_anemic": int(yte.sum()),
    }
    print("\nTEST:", json.dumps({k_: (round(v, 4) if isinstance(v, float) else v)
                                 for k_, v in test_metrics.items()}, indent=2))

    # 95% Wilson CI for accuracy (small-sample honesty)
    n, p = len(yte), accuracy_score(yte, pred)
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    test_metrics["accuracy_ci95"] = [round(center - half, 4), round(center + half, 4)]

    out = {
        "lock": lock,
        "split": {"seed": SEED, "test_size": TEST_SIZE, "n_train": len(ytr),
                  "n_test": len(yte), "stratify": "country_x_label"},
        "cv": {"folds": 5, "cv_F2_mean": lock["cv_F2_mean"], "cv_F2_std": lock["cv_F2_std"],
               "cv_F1_mean": lock["cv_F1_mean"], "cv_acc_mean": lock["cv_acc_mean"]},
        "test": test_metrics,
    }
    with open(RESULTS_DIR / "test_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)

    # ---- confusion matrix artifact ----
    cm = pd.DataFrame([[tn, fp], [fn, tp]],
                      index=["actual_non_anemic", "actual_anemic"],
                      columns=["pred_non_anemic", "pred_anemic"])
    cm.to_csv(RESULTS_DIR / "confusion_matrices" / "final_model.csv")

    # ---- permutation importance (descriptive, on test set; not used for selection) ----
    try:
        pi = permutation_importance(final, Xte, yte, scoring=lambda m, X_, y_: F2(
            y_, (m.predict_proba(X_)[:, 1] >= thr).astype(int)), n_repeats=20, random_state=SEED)
        imp = (pd.DataFrame({"feature": feat_cols, "importance_mean": pi.importances_mean,
                             "importance_std": pi.importances_std})
               .sort_values("importance_mean", ascending=False))
        imp.to_csv(RESULTS_DIR / "feature_importance" / "final_model_perm_importance.csv",
                   index=False)
        print("\nTop 12 features (permutation, test-set descriptive):")
        print(imp.head(12).to_string(index=False))
    except Exception as e:
        print("permutation importance skipped:", e)

    # ---- save the final fitted model + metadata for reproducibility ----
    import joblib
    joblib.dump({"pipeline": final, "threshold": thr,
                 "feature_cols": list(feat_cols), "lock": lock},
                RESULTS_DIR / "final_model.joblib")
    print("\nsaved: results/test_results.json, final_model.joblib, confusion matrix, importances")


if __name__ == "__main__":
    main()
