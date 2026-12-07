"""Secondary task: Hb regression (g/dL) — clearly marked SECONDARY.

Same leakage-safe protocol as classification:
- identical patient-level holdout (seed 42, stratified by country x Hb-quartile),
- group CV on the training partition only (groups = patient_id),
- small grids, scaler inside pipeline,
- single final test evaluation; naive median baseline reported for context.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_DIR, RESULTS_DIR, SEED, TEST_SIZE  # noqa: E402

warnings.filterwarnings("ignore")


def xgb_reg():
    from xgboost import XGBRegressor
    return XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=1,
                        subsample=0.9, colsample_bytree=0.9)


def model_space():
    return {
        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVR(kernel="rbf"))]),
            [{"clf__C": c, "clf__gamma": g, "clf__epsilon": e}
             for c in (1, 10, 100) for g in ("scale", 0.01) for e in (0.5, 1.0)],
        ),
        "RandomForest": (
            Pipeline([("clf", RandomForestRegressor(random_state=SEED, n_jobs=1))]),
            [{"clf__n_estimators": 300, "clf__max_depth": d}
             for d in (6, 12, None)],
        ),
        "XGBoost": (
            Pipeline([("clf", xgb_reg())]),
            [{"clf__n_estimators": n, "clf__max_depth": d, "clf__learning_rate": lr}
             for n in (200, 400) for d in (2, 3) for lr in (0.05, 0.1)],
        ),
        "LinearRegression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LinearRegression())]),
            [{}],
        ),
    }


def load_reg_xy(roi: str, preprocess: str):
    df = pd.read_csv(FEATURES_DIR / f"features_{roi}.csv")
    df = df[(df["preprocess"] == preprocess) & df["hb_g_dl"].notna()].reset_index(drop=True)
    drop_meta = ["patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
                 "roi_kind", "preprocess"]
    feat_cols = [c for c in df.columns if c not in drop_meta]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="any")  # regression needs complete rows after impute-free load
    y = df["hb_g_dl"].astype(float).to_numpy()
    groups = df["patient_id"].to_numpy()
    country = df["country"].to_numpy()
    return X, y, groups, country


def cv_eval(X, y, groups, est, grid, stratify_bins):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(X, stratify_bins, groups))
    best = None
    for params in grid or [{}]:
        maes = []
        for tr, va in splits:
            pipe = clone(est)
            pipe.set_params(**params)
            pipe.fit(X.iloc[tr], y[tr])
            maes.append(mean_absolute_error(y[va], pipe.predict(X.iloc[va])))
        m = float(np.mean(maes))
        if best is None or m < best["cv_MAE_mean"]:
            best = {"params": json.dumps(params), "cv_MAE_mean": m,
                    "cv_MAE_std": float(np.std(maes))}
    return best


def task(roi, prep, model_name):
    X, y, groups, country = load_reg_xy(roi, prep)
    bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    strat = np.array([f"{c}_{b}" for c, b in zip(country, bins)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)
    est, grid = model_space()[model_name]
    best = cv_eval(X.iloc[idx_tr], y[idx_tr], groups[idx_tr], est, grid, strat[idx_tr])
    return {"roi": roi, "preprocess": prep, "model": model_name, **best,
            "n_train": len(idx_tr), "n_test": len(idx_te)}


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    tasks = [(roi, prep, m) for roi in ("palpebral", "forniceal", "combined")
             for prep in ("raw", "clahe") for m in model_space()]
    rows = Parallel(n_jobs=-1)(delayed(task)(*t) for t in tasks)
    cv_df = pd.DataFrame(rows).sort_values("cv_MAE_mean")
    cv_df.to_csv(RESULTS_DIR / "regression_cv_results.csv", index=False)
    print(cv_df.head(8).to_string(index=False))

    # ---- final one-shot test with the CV-best regression config ----
    win = cv_df.iloc[0]
    X, y, groups, country = load_reg_xy(win["roi"], win["preprocess"])
    bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    strat = np.array([f"{c}_{b}" for c, b in zip(country, bins)])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strat)
    est, _ = model_space()[win["model"]]
    pipe = clone(est)
    pipe.set_params(**json.loads(win["params"]))
    pipe.fit(X.iloc[idx_tr], y[idx_tr])
    pred = pipe.predict(X.iloc[idx_te])
    med = np.median(y[idx_tr])
    test = {
        "model": win["model"], "roi": win["roi"], "preprocess": win["preprocess"],
        "params": win["params"], "cv_MAE_mean": win["cv_MAE_mean"],
        "cv_MAE_std": win["cv_MAE_std"],
        "test_MAE": mean_absolute_error(y[idx_te], pred),
        "test_RMSE": float(np.sqrt(mean_squared_error(y[idx_te], pred))),
        "test_R2": r2_score(y[idx_te], pred),
        "n_test": len(idx_te),
        "baseline_median_MAE": mean_absolute_error(y[idx_te], np.full(len(idx_te), med)),
    }
    with open(RESULTS_DIR / "regression_test_results.json", "w") as f:
        json.dump(test, f, indent=2, default=str)
    print("\nREGRESSION TEST:", json.dumps(test, indent=2, default=str))


if __name__ == "__main__":
    main()
