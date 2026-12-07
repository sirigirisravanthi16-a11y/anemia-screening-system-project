"""Stability analyses for the locked configuration (documented, not used for selection).

1. Multi-seed group-CV: F2 distribution across 5 different CV seeds.
2. Multi-seed holdout sensitivity: test metrics when the SAME locked pipeline is
   re-evaluated under 5 different holdout seeds. These are sensitivity analyses
   reported transparently; the PRIMARY result remains the seed-42 one-shot test.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED, TEST_SIZE  # noqa: E402
from train_classifiers import (F2, EXPERIMENTS, GROUP_DEFS, model_space,  # noqa: E402
                               load_xy, make_pipe, optimize_threshold)

warnings.filterwarnings("ignore")


def main() -> None:
    with open(RESULTS_DIR / "lock.json") as f:
        lock = json.load(f)
    prefixes = None if lock["experiment"] == "H_all" else \
        [GROUP_DEFS[g] for g in EXPERIMENTS[lock["experiment"]]]
    X, y, groups, country, _ = load_xy(lock["roi"], lock["preprocess"], prefixes)
    est, _ = model_space()[lock["model"]]
    k = None if lock["k_features"] == "all" else int(lock["k_features"])
    params = json.loads(lock["params"])

    # ---- 1. multi-seed CV stability (training partition, fixed holdout seed 42) ----
    strat = np.array([f"{c}_{v}" for c, v in zip(country, y)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)
    Xtr, ytr, gtr = X.iloc[idx_tr], y[idx_tr], groups[idx_tr]
    cv_rows = []
    for seed in [42, 43, 44, 45, 46]:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        f2s, f1s, accs = [], [], []
        for tr, va in sgkf.split(Xtr, ytr, gtr):
            pipe = make_pipe(clone(est), k)
            pipe.set_params(**params)
            pipe.fit(Xtr.iloc[tr], ytr[tr])
            score = pipe.predict_proba(Xtr.iloc[va])[:, 1]
            pred = (score >= optimize_threshold(ytr[va], score)).astype(int)
            f2s.append(F2(ytr[va], pred))
            f1s.append(f1_score(ytr[va], pred, zero_division=0))
            accs.append(accuracy_score(ytr[va], pred))
        cv_rows.append({"seed": seed, "cv_F2_mean": np.mean(f2s), "cv_F2_std": np.std(f2s),
                        "cv_F1_mean": np.mean(f1s), "cv_acc_mean": np.mean(accs)})
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(RESULTS_DIR / "cv_stability_multiseed.csv", index=False)
    print("multi-seed CV F2: %.4f ± %.4f" % (cv_df.cv_F2_mean.mean(), cv_df.cv_F2_mean.std()))

    # ---- 2. holdout-seed sensitivity (same locked pipeline/config, new random splits) ----
    sens_rows = []
    for seed in [42, 43, 44, 45, 46]:
        i_tr, i_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=seed, stratify=strat)
        Xa, ya, ga = X.iloc[i_tr], y[i_tr], groups[i_tr]
        pipe = make_pipe(clone(est), k)
        pipe.set_params(**params)
        # OOF threshold on this training partition
        oof = np.zeros(len(ya))
        for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                           random_state=seed).split(Xa, ya, ga):
            p2 = make_pipe(clone(est), k)
            p2.set_params(**params)
            p2.fit(Xa.iloc[tr], ya[tr])
            oof[va] = p2.predict_proba(Xa.iloc[va])[:, 1]
        thr = optimize_threshold(ya, oof)
        pipe.fit(Xa, ya)
        prob = pipe.predict_proba(X.iloc[i_te])[:, 1]
        pred = (prob >= thr).astype(int)
        sens_rows.append({
            "seed": seed, "F2": F2(y[i_te], pred),
            "F1": f1_score(y[i_te], pred, zero_division=0),
            "accuracy": accuracy_score(y[i_te], pred),
            "balanced_accuracy": balanced_accuracy_score(y[i_te], pred),
            "precision": precision_score(y[i_te], pred, zero_division=0),
            "recall": recall_score(y[i_te], pred, zero_division=0),
            "roc_auc": roc_auc_score(y[i_te], prob), "threshold": thr,
            "note": "sensitivity analysis; primary = seed 42",
        })
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(RESULTS_DIR / "test_sensitivity_multiseed.csv", index=False)
    print("multi-seed holdout F2: %.4f ± %.4f | acc: %.4f ± %.4f" % (
        sens.F2.mean(), sens.F2.std(), sens.accuracy.mean(), sens.accuracy.std()))
    print(sens.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
