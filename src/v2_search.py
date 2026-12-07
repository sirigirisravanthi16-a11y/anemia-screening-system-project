"""Steps 7-15 — V2 staged classical-ML search (development data only).

Staged to stay tractable on one machine (each stage gates the next):
- Stage A (screen): palpebral/full, {raw, clahe23}; selector x k x 11 models,
  coarse grid -> keeps top model families by CV F2.
- Stage B (roi x preproc x mask): top-3 families over every extracted
  (roi, mask, preproc) table, selector in {none, mutual_info}, k in {20,30,50}.
- Stage C (imbalance): SMOTE inside folds for the top family.
- Stage D (thresholds): OOF threshold table for the top-5 configs.
- Stage E (ensembles): soft voting / stacking on the top setup.

Leakage protocol (unchanged from V1, enforced in code):
- development partition = the frozen seed-42 train partition (163 patients);
  the 55-patient test partition is never read here.
- selectors and scalers fitted inside folds only; threshold from OOF only.
- MI selector seeded (random_state=SEED) => deterministic.

Outputs: results/v2_experiments/dev_cv_results.csv (checkpointed/resumable),
best_config.json (pre-lock winner), threshold_tables.csv.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import FEATURES_DIR, PROCESSED_DIR, RESULTS_DIR, SEED

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")

V2_DIR = RESULTS_DIR / "v2_experiments"
V2_DIR.mkdir(parents=True, exist_ok=True)

DEV_CSV = PROCESSED_DIR / "splits" / "dev_split.csv"
TEST_CSV = PROCESSED_DIR / "splits" / "test_split.csv"

# Identity/label columns that must NEVER enter the feature matrix (leakage guard).
NON_FEATURE_COLS = {"patient_id", "country", "sex", "age", "hb_g_dl",
                    "anemia_label", "roi_kind", "mask_variant", "preprocess"}

F2 = lambda y, p: fbeta_score(y, p, beta=2.0, zero_division=0)


def aligned_arrays(table: pd.DataFrame):
    """y / groups / strat taken FROM the feature table itself so X and y are
    row-aligned by construction (labels in the feature CSV were verified to
    match metadata in the data-integrity audit)."""
    y = table["anemia_label"].values.astype(int)
    groups = table["patient_id"].values
    strat = (table["country"].astype(str) + "_" + table["anemia_label"].astype(str)).values
    return y, groups, strat


def ensure_split_csvs():
    """Persist the frozen V1 patient-level split (seed 42) as CSVs once."""
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE

    DEV_CSV.parent.mkdir(parents=True, exist_ok=True)
    if DEV_CSV.exists() and TEST_CSV.exists():
        return
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    meta = meta[meta.anemia_label.notna()].reset_index(drop=True)
    strat = (meta.country.astype(str) + "_" + meta.anemia_label.astype(str)).values
    idx_tr, idx_te = train_test_split(np.arange(len(meta)), test_size=TEST_SIZE,
                                      shuffle=True, stratify=strat, random_state=SEED)
    meta.iloc[idx_tr].to_csv(DEV_CSV, index=False)
    meta.iloc[idx_te].to_csv(TEST_CSV, index=False)
    print(f"split persisted: dev={len(idx_tr)} test={len(idx_te)}")


def load_dev():
    dev = pd.read_csv(DEV_CSV)
    test = pd.read_csv(TEST_CSV)
    assert not (set(dev.patient_id) & set(test.patient_id)), "patient overlap!"
    return dev, test


def load_design(roi: str, mask_variant: str, preproc: str, dev_ids: set):
    table = pd.read_csv(FEATURES_DIR / f"v2_features_{roi}__{mask_variant}__{preproc}.csv")
    table = table[table["patient_id"].isin(dev_ids)].copy().reset_index(drop=True)
    feat_cols = [c for c in table.columns if c not in NON_FEATURE_COLS]
    forbidden = [c for c in feat_cols
                 if any(t in c.lower() for t in ("hb", "label", "sex", "age", "country"))]
    assert not forbidden, f"leakage guard tripped: {forbidden}"
    return table, feat_cols


# ------------------------------------------------------------- selectors ----
def make_selector(kind: str, k: int):
    if kind == "mutual_info":
        scorer = lambda X, y: mutual_info_classif(X, y, random_state=SEED)
    elif kind == "anova_f":
        scorer = f_classif
    elif kind == "l1_logistic":
        scorer = lambda X, y: np.abs(
            LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                               class_weight="balanced", max_iter=2000,
                               random_state=SEED).fit(X, y).coef_).ravel()
    else:
        raise ValueError(kind)
    return SelectKBest(scorer, k=k)


# ----------------------------------------------------------------- models ----
def model_space():
    """name -> (factory(param_dict), grid, needs_scaler)."""
    return {
        "LogisticRegression": (
            lambda p: LogisticRegression(C=p["C"], class_weight=p["cw"], max_iter=5000,
                                         random_state=SEED),
            [{"C": [0.03, 0.1, 0.3, 1.0, 3.0], "cw": [None, "balanced"]}], True),
        "LinearSVM": (
            lambda p: SVC(kernel="linear", C=p["C"], class_weight=p["cw"],
                          probability=True, random_state=SEED),
            [{"C": [0.03, 0.1, 0.3, 1.0], "cw": [None, "balanced"]}], True),
        "RBFSVM": (
            lambda p: SVC(kernel="rbf", C=p["C"], gamma=p["g"], class_weight=p["cw"],
                          probability=True, random_state=SEED),
            [{"C": [0.3, 1.0, 3.0], "g": ["scale", 0.01, 0.1],
              "cw": [None, "balanced"]}], True),
        "RandomForest": (
            lambda p: RandomForestClassifier(n_estimators=400, max_depth=p["md"],
                                             min_samples_leaf=p["msl"],
                                             max_features=p["mf"], class_weight=p["cw"],
                                             n_jobs=1, random_state=SEED),
            [{"md": [None, 6, 12], "msl": [1, 3], "mf": ["sqrt", 0.5],
              "cw": [None, "balanced"]}], False),
        "ExtraTrees": (
            lambda p: ExtraTreesClassifier(n_estimators=400, max_depth=p["md"],
                                           min_samples_leaf=p["msl"],
                                           max_features=p["mf"], class_weight=p["cw"],
                                           n_jobs=1, random_state=SEED),
            [{"md": [None, 8], "msl": [1, 3], "mf": ["sqrt", 0.5],
              "cw": [None, "balanced"]}], False),
        "XGBoost": (
            lambda p: XGBClassifier(n_estimators=200, max_depth=p["md"],
                                    learning_rate=p["lr"], min_child_weight=p["mcw"],
                                    subsample=0.9, colsample_bytree=0.9,
                                    scale_pos_weight=p["spw"], tree_method="hist",
                                    n_jobs=1, random_state=SEED, eval_metric="logloss"),
            [{"md": [2, 3], "lr": [0.05, 0.1], "mcw": [1, 5],
              "spw": [1.0, 1.385]}], False),
        "HistGB": (
            lambda p: HistGradientBoostingClassifier(max_depth=p["md"],
                                                     learning_rate=p["lr"],
                                                     max_leaf_nodes=p["mln"],
                                                     random_state=SEED),
            [{"md": [None, 3], "lr": [0.05, 0.1], "mln": [15, 31]}], False),
        "KNN": (
            lambda p: KNeighborsClassifier(n_neighbors=p["k"], weights=p["w"]),
            [{"k": [5, 7, 11], "w": ["uniform", "distance"]}], False),
        "DecisionTree": (
            lambda p: DecisionTreeClassifier(max_depth=p["md"], min_samples_leaf=p["msl"],
                                             class_weight=p["cw"], random_state=SEED),
            [{"md": [3, 5, None], "msl": [1, 5], "cw": [None, "balanced"]}], False),
        "GaussianNB": (
            lambda p: GaussianNB(var_smoothing=p["vs"]),
            [{"vs": [1e-9, 1e-7]}], False),
        "QDA": (
            lambda p: QuadraticDiscriminantAnalysis(solver="eigen",
                                                    shrinkage=p["shrink"]),
            [{"shrink": ["auto", 0.3, 0.6]}], True),
    }


SCALER_OK = {"LogisticRegression", "LinearSVM", "RBFSVM", "KNN", "GaussianNB",
             "QDA", "HistGB"}


# ------------------------------------------------------------------- CV ----
def build_pipeline(model_name, params, selector_kind, k, use_smote):
    steps = []
    if model_name in SCALER_OK:
        steps.append(("sc", StandardScaler()))
    if selector_kind != "none":
        steps.append(("sel", make_selector(selector_kind, k)))
    est = model_space()[model_name][0](params)
    if use_smote:
        return ImbPipeline(steps + [("smote", SMOTE(random_state=SEED, k_neighbors=3)),
                                    ("clf", est)])
    return Pipeline(steps + [("clf", est)])


def run_cv(model_name, params, selector_kind, k, X, y, groups, strat, use_smote):
    """Scaled/selected/SMOTEd inside each fold; returns OOF probabilities."""
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, va in skf.split(X, strat, groups):
        pl = build_pipeline(model_name, params, selector_kind, min(k, X.shape[1]),
                            use_smote)
        pl.fit(X[tr], y[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
    assert not np.isnan(oof).any()
    return oof


def metrics_at(y, prob, thr):
    pred = (prob >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": float(np.mean(pred[y == 0] == 0)) if (y == 0).any() else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2.0, zero_division=0),
    }


def best_f2_threshold(y, prob):
    best_thr, best_f2 = 0.5, F2(y, (prob >= 0.5).astype(int))
    for thr in np.arange(0.05, 0.96, 0.05):
        f2v = F2(y, (prob >= thr).astype(int))
        if f2v > best_f2:
            best_thr, best_f2 = float(thr), f2v
    return best_thr


# ------------------------------------------------------------- task runner ----
def eval_task(task: dict, X: np.ndarray, y, groups, strat) -> dict:
    oof = run_cv(task["model"], task["params"], task["selector"], task["k"],
                 X, y, groups, strat, task["smote"])
    thr = best_f2_threshold(y, oof)
    m = metrics_at(y, prob=oof, thr=thr)
    return {**{kk: task[kk] for kk in ("key", "stage", "model", "roi", "mask_variant",
                                       "preprocessing", "selector", "k", "smote")},
            "threshold": round(thr, 2),
            "params": json.dumps(task["params"], default=str),
            "cv_roc_auc": roc_auc_score(y, oof),
            **{f"cv_{kk}": v for kk, v in m.items()}}


def safe_eval(task: dict, X, y, groups, strat) -> dict:
    """eval_task wrapper that records failures instead of crashing the sweep."""
    try:
        return eval_task(task, X, y, groups, strat)
    except Exception as e:  # noqa: BLE001 - deliberate: keep the sweep alive
        return {**{kk: task[kk] for kk in ("key", "stage", "model", "roi", "mask_variant",
                                           "preprocessing", "selector", "k", "smote")},
                "threshold": np.nan, "params": json.dumps(task["params"], default=str),
                "note": f"failed: {type(e).__name__}: {str(e)[:120]}"}


def run_combo_tasks(tasks: list, roi, mask, preproc, dev_ids, out_csv, existing):
    """Evaluate all tasks for one feature table (parallel over tasks).

    Failing tasks are recorded with NaN metrics + error note (never hidden,
    never fatal to the sweep)."""
    table, cols = load_design(roi, mask, preproc, dev_ids)
    y, groups, strat = aligned_arrays(table)
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    new_tasks = [t for t in tasks if t["key"] not in existing]
    # QDA covariance needs n > p: only well-defined after selection to k<=50
    runnable = []
    for t in new_tasks:
        if t["model"] == "QDA" and t["selector"] == "none":
            existing[t["key"]] = {**{kk: t[kk] for kk in ("key", "stage", "model", "roi",
                                                            "mask_variant", "preprocessing",
                                                            "selector", "k", "smote")},
                                  "threshold": np.nan, "params": json.dumps(t["params"], default=str),
                                  "note": "skipped: QDA needs selector (n<p)"}
            continue
        runnable.append(t)
    if runnable:
        results = Parallel(n_jobs=7)(delayed(safe_eval)(t, X, y, groups, strat)
                                     for t in runnable)
        for t, r in zip(runnable, results):
            existing[t["key"]] = r
    return existing


def stage_a_tasks() -> list:
    tasks = []
    for sel_kind in ["none", "mutual_info", "anova_f", "l1_logistic"]:
        k_list = [None] if sel_kind == "none" else [10, 20, 30, 50]
        for k in k_list:
            for mname, (_f, grid, _s) in model_space().items():
                for params in ParameterGrid(grid):
                    key = f"A|{sel_kind}|{k}|{mname}|{json.dumps(params, sort_keys=True, default=str)}"
                    tasks.append({"key": key, "stage": "A", "model": mname,
                                  "roi": "palpebral", "mask_variant": "full",
                                  "preprocessing": "SCREEN", "selector": sel_kind,
                                  "k": k or 0, "smote": False, "params": params})
    return tasks


def stage_b_tasks(top_models: list) -> list:
    tasks = []
    combos = [(r, m, p) for r in ["palpebral", "forniceal", "combined"]
              for m in ["full", "eroded", "central"]
              for p in ["raw", "clahe18", "clahe23", "wb", "illumnorm", "denoise"]]
    for roi, mask, preproc in combos:
        if not (FEATURES_DIR / f"v2_features_{roi}__{mask}__{preproc}.csv").exists():
            continue
        for mname in top_models:
            _f, grid, _s = model_space()[mname]
            for sel_kind in ["none", "mutual_info"]:
                for k in ([None] if sel_kind == "none" else [20, 30, 50]):
                    for params in ParameterGrid(grid):
                        key = (f"B|{roi}|{mask}|{preproc}|{sel_kind}|{k}|{mname}|"
                               f"{json.dumps(params, sort_keys=True, default=str)}")
                        tasks.append({"key": key, "stage": "B", "model": mname,
                                      "roi": roi, "mask_variant": mask,
                                      "preprocessing": preproc, "selector": sel_kind,
                                      "k": k or 0, "smote": False, "params": params})
    return tasks


def stage_c_tasks(best_row) -> list:
    tasks = []
    for mname in [best_row.model]:
        _f, grid, _s = model_space()[mname]
        for k in [20, 30, 50]:
            for params in ParameterGrid(grid):
                key = (f"C|{best_row.roi}|{best_row.mask_variant}|{best_row.preprocessing}|"
                       f"{k}|{mname}|{json.dumps(params, sort_keys=True, default=str)}")
                tasks.append({"key": key, "stage": "C-smote", "model": mname,
                              "roi": best_row.roi, "mask_variant": best_row.mask_variant,
                              "preprocessing": best_row.preprocessing,
                              "selector": "mutual_info", "k": k, "smote": True,
                              "params": params})
    return tasks


def valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that actually produced metrics (drops recorded failures/skips)."""
    if "note" in df.columns:
        return df[df["note"].isna()]
    return df


def stage_d_thresholds(df: pd.DataFrame, dev_ids: set, top_n: int = 5) -> pd.DataFrame:
    """Stage D — OOF threshold tables for the top-N dev-CV configs.

    Re-runs each top config's deterministic group-CV and records screening
    metrics on a threshold grid so an operating point can be chosen from
    development data only (never from test)."""
    rows = []
    top = valid_rows(df)
    top = top[top.model.isin(model_space())]  # single models only (no ensembles)
    top = top.sort_values(["cv_f2", "cv_accuracy"], ascending=False).head(top_n)
    for _, r in top.iterrows():
        table, cols = load_design(r.roi, r.mask_variant, r.preprocessing, dev_ids)
        y, groups, strat = aligned_arrays(table)
        X = np.nan_to_num(table[cols].values.astype(np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        oof = run_cv(r.model, json.loads(r.params), r.selector,
                     int(r.k) if pd.notna(r.k) else None, X, y, groups, strat,
                     bool(r.smote))
        auc = roc_auc_score(y, oof)
        for thr in np.arange(0.05, 0.96, 0.05):
            m = metrics_at(y, oof, float(thr))
            rows.append({"model": r.model, "roi": r.roi,
                         "mask_variant": r.mask_variant,
                         "preprocessing": r.preprocessing,
                         "selector": r.selector, "k": r.k, "smote": r.smote,
                         "threshold": round(float(thr), 2), "cv_roc_auc": auc,
                         **m})
    out = pd.DataFrame(rows)
    out.to_csv(V2_DIR / "threshold_tables.csv", index=False)
    return out


def stage_e_ensembles(df: pd.DataFrame, dev_ids: set, existing: dict) -> dict:
    """Stage E — soft-voting / stacking ensembles of the top-3 model families
    on the best (roi, mask, preprocessing, selector, k) setup."""
    vdf = valid_rows(df)
    best = vdf.sort_values(["cv_f2", "cv_accuracy"], ascending=False).iloc[0]
    table, cols = load_design(best.roi, best.mask_variant,
                              best.preprocessing, dev_ids)
    y, groups, strat = aligned_arrays(table)
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    k = int(best.k)

    # top-3 distinct model families on this same table/selector/k
    # (selector matches the winner's — do NOT hardcode mutual_info)
    same = vdf[(vdf.roi == best.roi) & (vdf.mask_variant == best.mask_variant)
               & (vdf.preprocessing == best.preprocessing)
               & (vdf.selector == best.selector) & (vdf.k == best.k)]
    members = (same.sort_values("cv_f2", ascending=False)
               .drop_duplicates("model").head(3))
    if len(members) < 2:
        print("[stage E] skipped: fewer than 2 candidate members", flush=True)
        return existing

    def member_pipe(mname, params):
        steps = [("sc", StandardScaler())] if mname in SCALER_OK else []
        return Pipeline(steps + [("clf", model_space()[mname][0](params))])

    def ensemble_factory(method, use_smote):
        ests = [(row.model, member_pipe(row.model, json.loads(row.params)))
                for _, row in members.iterrows()]
        if method == "soft_vote":
            ens = VotingClassifier(estimators=ests, voting="soft")
        else:
            ens = StackingClassifier(
                estimators=ests,
                final_estimator=LogisticRegression(max_iter=5000,
                                                   random_state=SEED),
                cv=5)
        # mirror the winning single-model preprocessing (scaler + selector);
        # do NOT hardcode mutual_info — k=0 with selector=none means no selection
        steps = []
        if best.model in SCALER_OK:
            steps.append(("sc", StandardScaler()))
        if best.selector != "none":
            steps.append(("sel", make_selector(best.selector,
                                               min(k, X.shape[1]))))
        if use_smote:
            return ImbPipeline(steps + [("smote", SMOTE(random_state=SEED,
                                                        k_neighbors=3)),
                                        ("clf", ens)])
        return Pipeline(steps + [("clf", ens)])

    for method, label in [("soft_vote", "VotingSoft"),
                          ("stack", "StackingLR")]:
        for use_smote in ([False, True] if bool(best.smote) else [False]):
            key = (f"E|{best.roi}|{best.mask_variant}|{best.preprocessing}|"
                   f"{best.selector}|{k}|{label}|smote={use_smote}")
            if key in existing:
                continue
            try:
                skf = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                           random_state=SEED)
                oof = np.full(len(y), np.nan)
                for tr, va in skf.split(X, strat, groups):
                    pl = ensemble_factory(method, use_smote)
                    pl.fit(X[tr], y[tr])
                    oof[va] = pl.predict_proba(X[va])[:, 1]
                assert not np.isnan(oof).any()
                thr = best_f2_threshold(y, oof)
                m = metrics_at(y, oof, thr)
                existing[key] = {
                    "key": key, "stage": "E-ensemble", "model": label,
                    "roi": best.roi, "mask_variant": best.mask_variant,
                    "preprocessing": best.preprocessing,
                    "selector": best.selector, "k": k, "smote": use_smote,
                    "threshold": round(thr, 2),
                    "params": json.dumps(
                        {"members": [row.model for _, row in members.iterrows()]},
                        default=str),
                    "cv_roc_auc": roc_auc_score(y, oof),
                    **{f"cv_{kk}": v for kk, v in m.items()},
                }
                print(f"[stage E] {label} smote={use_smote}: "
                      f"F2={m['f2']:.3f}", flush=True)
            except Exception as e:  # noqa: BLE001 - keep the sweep alive
                existing[key] = {
                    "key": key, "stage": "E-ensemble", "model": label,
                    "roi": best.roi, "mask_variant": best.mask_variant,
                    "preprocessing": best.preprocessing,
                    "selector": best.selector, "k": k, "smote": use_smote,
                    "threshold": np.nan, "params": "{}",
                    "note": f"failed: {type(e).__name__}: {str(e)[:120]}"}
    return existing


def backfill_keys(prev: pd.DataFrame, tasks_a: list) -> pd.DataFrame:
    """Checkpoint rows written before the 'key' column existed (run interrupted
    after stage-A raw, before stage-A clahe): rebuild keys from
    (preprocessing, selector, k, model, params) by matching against the
    generated task keys (raw + clahe screening variants)."""
    if "key" in prev.columns and prev["key"].notna().all():
        return prev
    lookup = {}
    for t in tasks_a:
        p_json = json.dumps(t["params"], sort_keys=True, default=str)
        lookup[(t["model"], t["selector"], t["k"], p_json, "raw")] = t["key"]
        clahe_key = "A-clahe|" + t["key"][2:]
        lookup[(t["model"], t["selector"], t["k"], p_json, "clahe23")] = clahe_key

    def mk(r) -> str:
        p = r.get("params")
        p_json = (json.dumps(json.loads(str(p)), sort_keys=True, default=str)
                  if pd.notna(p) else "null")
        hit = lookup.get((r["model"], r["selector"], int(r["k"]), p_json,
                          str(r["preprocessing"])))
        assert hit, f"cannot backfill key for {r['model']}|{r['selector']}|{r['k']}|{p_json}"
        return hit

    assert (prev.stage == "A").all() and \
        prev.preprocessing.isin(["raw", "clahe23"]).all(), \
        "unexpected checkpoint content for backfill"
    prev = prev.copy()
    prev["key"] = [mk(r) for _, r in prev.iterrows()]
    assert prev["key"].is_unique, "backfilled keys are not unique"
    print(f"backfilled {len(prev)} checkpoint rows with keys", flush=True)
    return prev


def main():
    ensure_split_csvs()
    dev, _ = load_dev()
    dev_ids = set(dev.patient_id)
    out_csv = V2_DIR / "dev_cv_results.csv"

    # ---------- Stage A: screen selectors x k x models on palpebral ----------
    tasks_a = stage_a_tasks()
    existing = {}
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        prev = backfill_keys(prev, tasks_a)
        existing = {r["key"]: r.to_dict() for _, r in prev.iterrows()}
    print(f"[stage A] {len(tasks_a)} tasks, {len(existing)} already done", flush=True)
    # screening table: palpebral/full/raw is used for all SCREEN tasks
    screen_tasks = []
    for t in tasks_a:
        t2 = dict(t)
        if t2["preprocessing"] == "SCREEN":
            t2["preprocessing"] = "raw"
        screen_tasks.append(t2)
    # split screen tasks by preprocessing actually evaluated (raw + clahe23)
    raw_tasks, clahe_tasks = [], []
    for t, t2 in zip(tasks_a, screen_tasks):
        t3 = dict(t2)
        t3["key"] = t3["key"].replace("A|", "A-clahe|", 1)
        t3["preprocessing"] = "clahe23"
        raw_tasks.append(t2)
        clahe_tasks.append(t3)
    existing = run_combo_tasks(raw_tasks, "palpebral", "full", "raw", dev_ids,
                               out_csv, existing)
    pd.DataFrame(list(existing.values())).to_csv(out_csv, index=False)
    print(f"[stage A] raw done ({len(existing)} rows)", flush=True)
    existing = run_combo_tasks(clahe_tasks, "palpebral", "full", "clahe23", dev_ids,
                               out_csv, existing)
    pd.DataFrame(list(existing.values())).to_csv(out_csv, index=False)
    print(f"[stage A] clahe23 done ({len(existing)} rows)", flush=True)

    df = pd.DataFrame(list(existing.values()))
    # screen on raw only for family ranking (clahe confirmed later in stage B)
    df_a = df[df.stage == "A"]
    top = df_a.sort_values(["cv_f2", "cv_accuracy"], ascending=False).head(12)
    print("\nTOP-12 stage-A configs by CV F2:")
    print(top[["model", "selector", "k", "threshold", "cv_f2", "cv_accuracy",
               "cv_recall", "cv_specificity"]].to_string(index=False))
    top_models = top["model"].value_counts().head(3).index.tolist()
    print("top-3 model families:", top_models, flush=True)

    # ---------- Stage B: roi x mask x preprocessing for top families ----------
    tasks_b = stage_b_tasks(top_models)
    print(f"[stage B] {len(tasks_b)} tasks", flush=True)
    by_combo = {}
    for t in tasks_b:
        by_combo.setdefault((t["roi"], t["mask_variant"], t["preprocessing"]), []).append(t)
    done = 0
    for (roi, mask, preproc), tasks in sorted(by_combo.items()):
        existing = run_combo_tasks(tasks, roi, mask, preproc, dev_ids, out_csv, existing)
        done += 1
        pd.DataFrame(list(existing.values())).to_csv(out_csv, index=False)
        if done % 6 == 0:
            print(f"[stage B] {done}/{len(by_combo)} combos done", flush=True)
    print(f"[stage B] all {len(by_combo)} combos done", flush=True)

    df = pd.DataFrame(list(existing.values()))
    top = df.sort_values(["cv_f2", "cv_accuracy"], ascending=False).head(10)
    print("\nTOP-10 after stage B:")
    print(top[["stage", "model", "roi", "mask_variant", "preprocessing", "selector",
               "k", "threshold", "cv_f2", "cv_accuracy", "cv_recall",
               "cv_specificity"]].to_string(index=False))

    # ---------- Stage C: SMOTE inside folds for the top config family ----------
    df_abc = valid_rows(df)
    df_abc = df_abc[df_abc.model.isin(model_space())]  # exclude any ensemble rows
    best_row = df_abc.sort_values(["cv_f2", "cv_accuracy"], ascending=False).iloc[0]
    tasks_c = stage_c_tasks(best_row)
    existing = run_combo_tasks(tasks_c, best_row.roi, best_row.mask_variant,
                               best_row.preprocessing, dev_ids, out_csv, existing)
    pd.DataFrame(list(existing.values())).to_csv(out_csv, index=False)
    print(f"[stage C] SMOTE tasks done ({len(tasks_c)})", flush=True)

    df = pd.DataFrame(list(existing.values()))
    df.to_csv(V2_DIR / "model_selection_table.csv", index=False)
    top = valid_rows(df).sort_values(["cv_f2", "cv_accuracy"], ascending=False)
    print("\nTOP-10 final dev-CV (model_selection_table):")
    print(top.head(10)[["stage", "model", "roi", "mask_variant", "preprocessing",
                        "selector", "k", "smote", "threshold", "cv_f2",
                        "cv_accuracy", "cv_recall", "cv_specificity"]].to_string(index=False))

    # ---------- Stage D: OOF threshold tables for top-5 dev-CV configs ----------
    thr_tbl = stage_d_thresholds(df, dev_ids)
    print(f"[stage D] threshold table: {len(thr_tbl)} rows, "
          f"{thr_tbl.model.nunique() if len(thr_tbl) else 0} configs", flush=True)

    # ---------- Stage E: soft-voting / stacking ensembles on the best setup ----
    existing = stage_e_ensembles(df, dev_ids, existing)
    pd.DataFrame(list(existing.values())).to_csv(out_csv, index=False)

    # ---------- Final selection: single-model dev-CV winner vs ensembles -------
    df = pd.DataFrame(list(existing.values()))
    df.to_csv(V2_DIR / "model_selection_table.csv", index=False)
    top = valid_rows(df).sort_values(["cv_f2", "cv_accuracy"], ascending=False)
    print("\nTOP-10 after stage E:")
    print(top.head(10)[["stage", "model", "roi", "mask_variant", "preprocessing",
                        "selector", "k", "smote", "threshold", "cv_f2",
                        "cv_accuracy", "cv_recall", "cv_specificity"]].to_string(index=False))

    best = top.iloc[0]
    (V2_DIR / "best_config.json").write_text(json.dumps({
        "model": best.model, "roi": best.roi, "mask_variant": best.mask_variant,
        "preprocessing": best.preprocessing, "selector": best.selector,
        "k": int(best.k), "smote": bool(best.smote),
        "threshold": float(best.threshold), "params": json.loads(best.params),
        "cv_metrics": {kk: float(best[kk]) for kk in
                       ["cv_accuracy", "cv_balanced_accuracy", "cv_precision",
                        "cv_recall", "cv_specificity", "cv_f1", "cv_f2",
                        "cv_roc_auc"]},
    }, indent=2))
    print("\nwrote best_config.json (pre-lock)", flush=True)


if __name__ == "__main__":
    main()
