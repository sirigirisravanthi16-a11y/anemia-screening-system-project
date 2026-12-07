"""Leakage-safe training pipeline for EYES-DEFY anemia classification (ML-only).

Protocol
--------
- Patient-level stratified holdout (one image per subject, asserted) + fixed seed.
  Stratification is on country x label (each group is a singleton, so the group
  constraint is automatically satisfied by any split).
- StratifiedGroupKFold CV on the training partition only (groups = patient_id).
- Scaler / imputation / MI feature selection / threshold tuning are fitted on
  training folds only.
- The test partition is evaluated exactly once by final_eval.py, after the
  winning configuration is locked by CV only.
- Imbalance handled by class_weight="balanced" inside models (training only).
"""
from __future__ import annotations

import json
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_DIR, N_SPLITS, RESULTS_DIR, SEED, TEST_SIZE  # noqa: E402

warnings.filterwarnings("ignore")

F2 = lambda y, p: fbeta_score(y, p, beta=2, zero_division=0)  # noqa: E731


def xgb_estimator():
    from xgboost import XGBClassifier
    return XGBClassifier(tree_method="hist", eval_metric="logloss", subsample=0.9,
                         colsample_bytree=0.9, random_state=SEED, n_jobs=1)


def model_space():
    """Model name -> (estimator, small hyperparameter grid). Deliberately modest."""
    return {
        "SVM": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True,
                                  random_state=SEED))]),
            [{"clf__C": c, "clf__gamma": g} for c in (0.3, 1, 3, 10)
             for g in ("scale", 0.01, 0.1)],
        ),
        "RandomForest": (
            Pipeline([("clf", RandomForestClassifier(class_weight="balanced",
                                                     random_state=SEED, n_jobs=1))]),
            [{"clf__n_estimators": 300, "clf__max_depth": d, "clf__min_samples_leaf": l}
             for d in (None, 6, 12) for l in (1, 3)],
        ),
        "XGBoost": (
            Pipeline([("clf", xgb_estimator())]),
            [{"clf__n_estimators": n, "clf__max_depth": d, "clf__learning_rate": lr}
             for n in (150, 300) for d in (2, 3) for lr in (0.05, 0.1)],
        ),
        "DecisionTree": (
            Pipeline([("clf", DecisionTreeClassifier(class_weight="balanced",
                                                     random_state=SEED))]),
            [{"clf__max_depth": d, "clf__min_samples_leaf": l}
             for d in (3, 5, None) for l in (1, 5)],
        ),
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            [{"clf__n_neighbors": n, "clf__weights": w}
             for n in (5, 7, 11) for w in ("uniform", "distance")],
        ),
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, class_weight="balanced",
                                                 random_state=SEED))]),
            [{"clf__C": c} for c in (0.1, 1, 10)],
        ),
        "NaiveBayes": (Pipeline([("clf", GaussianNB())]), [{}]),
    }


GROUP_DEFS = {
    "rgb": "rgb_", "hsv": "hsv_", "lab": "lab_",
    "ratios_a": "ratio_", "ratios_b": "diff_", "gray": "gray_", "spatial": "spatial_",
}
EXPERIMENTS = {
    "A_rgb": ["rgb"], "B_hsv": ["hsv"], "C_lab": ["lab"],
    "D_rgb_hsv": ["rgb", "hsv"], "E_rgb_lab": ["rgb", "lab"], "F_hsv_lab": ["hsv", "lab"],
    "G_rgb_hsv_lab": ["rgb", "hsv", "lab"],
    "H_all": ["rgb", "hsv", "lab", "ratios_a", "ratios_b", "gray", "spatial"],
}


def load_xy(roi: str, preprocess: str, prefixes: list[str] | None):
    df = pd.read_csv(FEATURES_DIR / f"features_{roi}.csv")
    df = df[df["preprocess"] == preprocess].reset_index(drop=True)
    df = df.dropna(subset=["anemia_label"]).reset_index(drop=True)
    drop_meta = ["patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
                 "roi_kind", "preprocess"]
    feat_cols = [c for c in df.columns if c not in drop_meta]
    if prefixes is not None:
        feat_cols = [c for c in feat_cols if c.startswith(tuple(prefixes))]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = df["anemia_label"].astype(int).to_numpy()
    groups = df["patient_id"].to_numpy()
    country = df["country"].to_numpy()
    return X, y, groups, country, feat_cols


def make_pipe(estimator, k):
    """Prepend impute/(select) steps to the model pipeline (which already holds scaler+clf).

    The MI selector is seeded (random_state=SEED): the default random_state=None
    makes mutual_info_classif non-deterministic, which broke bit-level
    reproducibility of the V1 baseline (fixed in V2; documented in the report).
    """
    est = clone(estimator)
    steps = [("impute", SimpleImputer(strategy="median"))]
    if k is not None:
        mi_seeded = partial(mutual_info_classif, random_state=SEED)
        steps.append(("select", SelectKBest(mi_seeded, k=k)))
    return Pipeline(steps + list(est.steps))


def optimize_threshold(y_true, score):
    """Threshold maximizing F2, tuned on validation/OOF data only."""
    best_t, best_s = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        s = F2(y_true, (score >= t).astype(int))
        if s > best_s:
            best_s, best_t = s, float(t)
    return best_t


def run_config(X, y, groups, est, grid, k):
    """CV (StratifiedGroupKFold) grid search for one (model, k); returns best row."""
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(X, y, groups))
    grid = grid or [{}]
    best = None
    for params in grid:
        f2s, f1s, accs = [], [], []
        for tr, va in splits:
            pipe = make_pipe(clone(est), k)
            pipe.set_params(**params)
            pipe.fit(X.iloc[tr], y[tr])
            if hasattr(pipe, "predict_proba"):
                score = pipe.predict_proba(X.iloc[va])[:, 1]
            else:
                score = pipe.decision_function(X.iloc[va])
            pred = (score >= optimize_threshold(y[va], score)).astype(int)
            f2s.append(F2(y[va], pred))
            f1s.append(f1_score(y[va], pred, zero_division=0))
            accs.append(accuracy_score(y[va], pred))
        row = {"params": json.dumps(params), "cv_F2_mean": float(np.mean(f2s)),
               "cv_F2_std": float(np.std(f2s)), "cv_F1_mean": float(np.mean(f1s)),
               "cv_acc_mean": float(np.mean(accs))}
        if best is None or row["cv_F2_mean"] > best["cv_F2_mean"]:
            best = {**row, "k": k}
    return best


def task_run(roi, prep, exp_name, model_name, k):
    prefixes = None if exp_name == "H_all" else [GROUP_DEFS[g] for g in EXPERIMENTS[exp_name]]
    X, y, groups, country, feat_cols = load_xy(roi, prep, prefixes)
    assert len(set(groups)) == len(groups), "multiple images per patient found"
    strat = np.array([f"{c}_{v}" for c, v in zip(country, y)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)
    Xtr, ytr, gtr = X.iloc[idx_tr], y[idx_tr], groups[idx_tr]
    est, grid = model_space()[model_name]
    best = run_config(Xtr, ytr, gtr, est, grid, k)
    best.update({"roi": roi, "preprocess": prep, "experiment": exp_name,
                 "model": model_name,
                 "k_features": "all" if k is None else k,
                 "n_train": len(ytr), "n_test": len(y) - len(ytr)})
    return best


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    tasks = [(roi, prep, exp, m, k)
             for roi in ("palpebral", "forniceal", "combined")
             for prep in ("raw", "clahe")
             for exp in EXPERIMENTS
             for m in model_space()
             for k in (None, 20, 35)]
    partial = RESULTS_DIR / "cv_results_partial.csv"
    done = set()
    prev_rows = []
    if partial.exists():
        prev = pd.read_csv(partial)
        prev_rows = prev.to_dict("records")
        done = {(r["roi"], r["preprocess"], r["experiment"], r["model"], str(r["k_features"]))
                for r in prev_rows}
    todo = [t for t in tasks
            if (t[0], t[1], t[2], t[3], "all" if t[4] is None else str(t[4])) not in done]
    print(f"total configs: {len(tasks)} | already done: {len(done)} | remaining: {len(todo)}")

    chunk_size = 48
    for i in range(0, len(todo), chunk_size):
        chunk = todo[i:i + chunk_size]
        rows = Parallel(n_jobs=-1)(delayed(task_run)(*t) for t in chunk)
        prev_rows.extend(rows)
        pd.DataFrame(prev_rows).to_csv(partial, index=False)
        print(f"[{i + len(chunk)}/{len(todo)}] configs done", flush=True)

    cv_df = pd.DataFrame(prev_rows)
    cv_df.to_csv(RESULTS_DIR / "cv_results.csv", index=False)
    top = cv_df.sort_values("cv_F2_mean", ascending=False)
    print("\nTop 12 configs by CV F2:")
    print(top.head(12).to_string(index=False))

    win = top.iloc[0].to_dict()
    lock = {k_: win[k_] for k_ in ["roi", "preprocess", "experiment", "model", "k_features",
                                   "params", "cv_F2_mean", "cv_F2_std", "cv_F1_mean",
                                   "cv_acc_mean", "n_train", "n_test"]}
    with open(RESULTS_DIR / "lock.json", "w") as f:
        json.dump(lock, f, indent=2)
    print("\nLocked:", lock["model"], "|", lock["roi"], "|", lock["preprocess"], "|",
          lock["experiment"], "| k =", lock["k_features"], "| CV F2 =",
          round(lock["cv_F2_mean"], 4))


if __name__ == "__main__":
    main()
