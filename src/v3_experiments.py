"""V3 — quality-aware ablation on the DEVELOPMENT cohort only (no test access).

Experiments (feature groups over the V2 palpebral/full/clahe23 baseline):
  A: G0 (V2 baseline, 324 feats)
  B: G0 + image-quality (13)
  C: G0 + ROI/mask-quality (8)
  D: G0 + image-quality + ROI-quality (21)
  E: G0 + spatial color (24)
  F: G0 + image-quality + ROI-quality + spatial color (45 new; 369 total)

Protocol (identical across A-F, reused from v2_search):
  - dev cohort only (162 subjects, frozen split files)
  - 5-fold StratifiedGroupKFold(shuffle=True, random_state=42) over patients
  - 8 classical models x 2 fixed param sets each (Hyperparameters held small on
    purpose: the treatment variable is the feature GROUP, not the hyperparams;
    the V2 winner's HistGB params are included verbatim)
  - selectors: none | mutual_info(k=30) | mutual_info(k=60), fitted inside folds
  - threshold: F2-optimal from pooled dev OOF only (per config)
  - reported: pooled-OOF metrics + per-fold std at the selected threshold

Outputs:
  results/v3/dev_cv_results.csv   (all configs, checkpointed/resumable)
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")

V3_DIR = RESULTS_DIR / "v3"
V3_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = V3_DIR / "dev_cv_results.csv"

ROI, MASK, PREP = "palpebral", "full", "clahe23"  # locked V2 viewpoint

QUALITY = ["q_brightness_mean", "q_brightness_std", "q_contrast_rms",
           "q_brightness_p05", "q_brightness_p95", "q_dynamic_range",
           "q_clipped_hi_frac", "q_clipped_lo_frac", "q_low_intensity_frac",
           "q_high_intensity_frac", "q_saturation_mean", "q_saturation_std",
           "q_gray_entropy_extra"]

MASKQ = ["qm_bbox_w", "qm_bbox_h", "qm_valid_pixels", "qm_bbox_fill_ratio",
         "qm_extent", "qm_compactness", "qm_occupancy_q25", "qm_occupancy_q75"]

SPATIAL = [f"qs_q{q}_{s}" for q in (1, 2, 3, 4) for s in
           ("rgb_mean", "rgb_std", "rgb_median", "sat_mean", "lab_a_mean", "lab_b_mean")]

GROUPS = {"A": [], "B": QUALITY, "C": MASKQ, "D": QUALITY + MASKQ,
          "E": SPATIAL, "F": QUALITY + MASKQ + SPATIAL}
EXP_NAMES = {"A": "A_baseline", "B": "B_plus_imgquality", "C": "C_plus_roiquality",
             "D": "D_plus_bothquality", "E": "E_plus_spatial", "F": "F_full"}

# 2 fixed param sets per model (V2 winner params included for HistGB)
PARAM_SETS = {
    "LogisticRegression": [{"C": 0.3, "cw": "balanced"}, {"C": 1.0, "cw": "balanced"}],
    "LinearSVM": [{"C": 0.1, "cw": "balanced"}, {"C": 0.3, "cw": "balanced"}],
    "RBFSVM": [{"C": 1.0, "g": "scale", "cw": "balanced"},
               {"C": 3.0, "g": 0.01, "cw": "balanced"}],
    "RandomForest": [{"md": None, "msl": 3, "mf": 0.5, "cw": "balanced"},
                     {"md": 12, "msl": 1, "mf": "sqrt", "cw": "balanced"}],
    "ExtraTrees": [{"md": None, "msl": 3, "mf": 0.5, "cw": "balanced"},
                   {"md": 8, "msl": 1, "mf": "sqrt", "cw": "balanced"}],
    "HistGB": [{"lr": 0.1, "md": None, "mln": 15},          # exact V2 winner params
               {"lr": 0.05, "md": 3, "mln": 31}],
    "XGBoost": [{"md": 2, "lr": 0.05, "mcw": 5, "spw": 1.385},
                {"md": 3, "lr": 0.1, "mcw": 1, "spw": 1.385}],
    "KNN": [{"k": 7, "w": "distance"}, {"k": 11, "w": "uniform"}],
}
SELECTORS = [("none", None), ("mutual_info", 30), ("mutual_info", 60)]

# fixed selection rule (declared before results; see V3_MODEL_SELECTION.md)
RECALL_FLOOR, SPEC_FLOOR = 0.85, 0.70


def load_merged(dev_ids: set) -> tuple[pd.DataFrame, list, list]:
    table = pd.read_csv(vs.FEATURES_DIR / f"v2_features_{ROI}__{MASK}__{PREP}.csv")
    v3 = pd.read_csv(vs.FEATURES_DIR / "v3_quality_spatial_features.csv")
    v3cols = QUALITY + MASKQ + SPATIAL
    table = table.merge(v3[["patient_id"] + v3cols], on="patient_id", how="left")
    assert table.patient_id.is_unique
    missing_v3 = table.loc[table[v3cols].isna().any(axis=1), "patient_id"].tolist()
    assert all(table.loc[table.patient_id.isin(missing_v3), "anemia_label"].isna()), \
        f"V3 features missing for labeled subjects: {missing_v3}"
    # drop the known no-Hb subject (italy_093): never used by any experiment
    table = table[table.anemia_label.notna()]
    table = table[table.patient_id.isin(dev_ids)].reset_index(drop=True)
    base_cols = [c for c in table.columns
                 if c not in vs.NON_FEATURE_COLS and c not in v3cols]
    return table, base_cols, v3cols


def evaluate_config(model, params, sel, k, exp, table, base_cols, v3cols) -> dict:
    cols = base_cols if exp == "A" else base_cols + v3cols
    y, groups, strat = vs.aligned_arrays(table)
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    skf = vs.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, strat, groups))
    oof = np.full(len(y), np.nan)
    for tr, va in splits:
        pl = vs.build_pipeline(model, params, sel, min(k, X.shape[1]) if k else 0, False)
        pl.fit(X[tr], y[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
    assert not np.isnan(oof).any()

    thr = vs.best_f2_threshold(y, oof)  # dev-OOF only
    m = vs.metrics_at(y, oof, thr)
    pred = (oof >= thr).astype(int)
    per_fold = [vs.metrics_at(y[va], oof[va], thr) for _, va in splits]
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 0) & (y == 1)).sum())
    fn = int(((pred == 1) & (y == 0)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    pkey = json.dumps(params, sort_keys=True, default=str)
    return {
        "key": f"{exp}|{model}|{pkey}|{sel}|{k or 0}",
        "experiment": exp, "experiment_name": EXP_NAMES[exp],
        "n_new_features": len(GROUPS[exp]),
        "model": model, "params": pkey, "selector": sel, "k": k or 0,
        "threshold": round(thr, 2), "n_dev_subjects": len(y),
        "n_anemic": int(y.sum()),
        "oof_accuracy": m["accuracy"], "oof_balanced_accuracy": m["balanced_accuracy"],
        "oof_precision": m["precision"], "oof_recall": m["recall"],
        "oof_specificity": m["specificity"], "oof_f1": m["f1"], "oof_f2": m["f2"],
        "oof_roc_auc": float(roc_auc_score(y, oof)),
        "oof_tp": tp, "oof_fp": fp, "oof_fn": fn, "oof_tn": tn,
        "fold_std_accuracy": float(np.std([p["accuracy"] for p in per_fold])),
        "fold_std_recall": float(np.std([p["recall"] for p in per_fold])),
        "fold_std_specificity": float(np.std([p["specificity"] for p in per_fold])),
        "fold_std_f2": float(np.std([p["f2"] for p in per_fold])),
    }


def safe_eval(task):
    model, params, sel, k, exp = task
    try:
        return evaluate_config(model, params, sel, k, exp, *eval_args)
    except Exception as e:  # noqa: BLE001 - record and continue
        return {"key": f"{exp}|{model}|{json.dumps(params, sort_keys=True, default=str)}|{sel}|{k or 0}",
                "experiment": exp, "model": model, "selector": sel, "k": k or 0,
                "note": f"failed: {type(e).__name__}: {str(e)[:100]}"}


eval_args = None  # set in main; avoids re-pickling the table per task


def main() -> None:
    global eval_args
    vs.ensure_split_csvs()
    dev, _ = vs.load_dev()
    table, base_cols, v3cols = load_merged(set(dev.patient_id))
    eval_args = (table, base_cols, v3cols)
    print(f"dev subjects: {len(table)} | base feats: {len(base_cols)} | "
          f"v3 feats: {len(v3cols)}", flush=True)

    existing: dict[str, dict] = {}
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV)
        existing = {r["key"]: r for _, r in prev.iterrows() if pd.notna(r.get("key"))}

    tasks = [(m, p, s, k, e) for e in GROUPS for m in PARAM_SETS
             for p in PARAM_SETS[m] for s, k in SELECTORS]
    todo = [t for t in tasks
            if f"{t[4]}|{t[0]}|{json.dumps(t[1], sort_keys=True, default=str)}|{t[2]}|{t[3] or 0}"
            not in existing]
    print(f"{len(tasks)} configs, {len(todo)} to run", flush=True)

    results = Parallel(n_jobs=7, verbose=0)(delayed(safe_eval)(t) for t in todo)
    rows = list(existing.values()) + results
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    valid = df.dropna(subset=["oof_f2"])
    print("\n=== dev-OOF top 12 by F2 ===")
    top = valid.sort_values("oof_f2", ascending=False).head(12)
    print(top[["experiment", "model", "selector", "k", "threshold", "oof_f2",
               "oof_recall", "oof_specificity", "oof_roc_auc"]].to_string(index=False))
    sane = valid[(valid.oof_recall >= RECALL_FLOOR) & (valid.oof_specificity >= SPEC_FLOOR)]
    print(f"\nscreening-sane configs (recall>={RECALL_FLOOR}, spec>={SPEC_FLOOR}): {len(sane)}")
    if len(sane):
        print(sane.sort_values("oof_f2", ascending=False).head(8)[
            ["experiment", "model", "params", "selector", "k", "threshold",
             "oof_f2", "oof_recall", "oof_specificity", "oof_accuracy"]].to_string(index=False))
    failed = df[df.get("note").notna()] if "note" in df.columns else df.iloc[0:0]
    print(f"\nfailed configs: {len(failed)}")
    if len(failed):
        print(failed[["experiment", "model", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
