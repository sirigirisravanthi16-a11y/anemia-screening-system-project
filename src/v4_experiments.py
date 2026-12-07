"""V4 — acquisition robustness & quality-control research (dev cohort only).

Experiments (all classical ML, all DEVELOPMENT-only unless stated):
  1  Site robustness: India->Italy and Italy->India held-out evaluation using
     the frozen V2/V3 configuration (no re-tuning).
  2  Grouped-CV stability: fold tables + pooled OOF for the frozen config.
  3  Quality predictability: leakage-safe patient-level CV predicting whether
     the baseline's OOF prediction is correct, from inference-available quality
     features only.
  4  Reject option: retention levels (100/95/90/85/80%) with thresholds derived
     from dev OOF only; metrics always reported WITH coverage.
  5  Quality strata: dev-derived terciles on a QC score; performance per stratum.
  6  Robustness ablation: 5 controlled alternatives vs the frozen baseline.

Outputs: results/v4/*.csv + console summary consumed by the V4 markdown docs.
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")

V4_DIR = RESULTS_DIR / "v4"
V4_DIR.mkdir(parents=True, exist_ok=True)

F2 = lambda y, p: fbeta_score(y, p, beta=2.0, zero_division=0)

PARAMS = {"lr": 0.1, "md": None, "mln": 15}  # frozen V2/V3 winner
THR = 0.15


def build_pipe() -> Pipeline:
    return Pipeline([("sc", StandardScaler()),
                     ("clf", HistGradientBoostingClassifier(
                         max_depth=PARAMS["md"], learning_rate=PARAMS["lr"],
                         max_leaf_nodes=PARAMS["mln"], random_state=SEED))])


def metric_block(y, pred, prob) -> dict:
    tn = int(((pred == 0) & (y == 0)).sum())   # true negative
    fp = int(((pred == 1) & (y == 0)).sum())   # false positive
    fn = int(((pred == 0) & (y == 1)).sum())   # false negative
    tp = int(((pred == 1) & (y == 1)).sum())   # true positive
    return {"n": len(y), "n_anemic": int(y.sum()),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "sensitivity": recall_score(y, pred, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "f1": f1_score(y, pred, zero_division=0), "f2": F2(y, pred),
            "roc_auc": roc_auc_score(y, prob) if len(set(y)) > 1 else np.nan,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def oof_predictions(table, cols, y, strat, groups):
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    folds = []
    for i, (tr, va) in enumerate(skf.split(X, strat, groups)):
        pl = build_pipe()
        pl.fit(X[tr], y[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
        folds.append({"fold": i + 1, "n_val_subjects": len(va),
                      "n_val_anemic": int(y[va].sum()),
                      "n_train_subjects": len(tr),
                      "n_train_anemic": int(y[tr].sum())})
    assert not np.isnan(oof).any()
    return oof, X, folds


def main() -> None:
    dev, test = vs.load_dev()
    table, base_cols, v3cols = v3x.load_merged(set(dev.patient_id))
    y, groups, strat = vs.aligned_arrays(table)
    country = table.country.values
    qc_cols = [c for c in v3cols if c.startswith(("q_", "qm_"))]
    print(f"dev n={len(y)} anemic={y.sum()} | india={(country=='India').sum()} "
          f"italy={(country=='Italy').sum()}", flush=True)

    oof, X, folds = oof_predictions(table, base_cols, y, strat, groups)
    pred = (oof >= THR).astype(int)

    # ---------------- 1. site robustness (train one site -> eval other) ------
    rows = []
    for train_site, eval_site in [("India", "Italy"), ("Italy", "India")]:
        tr_m, te_m = country == train_site, country == eval_site
        pl = build_pipe()
        pl.fit(X[tr_m], y[tr_m])
        prob_s = pl.predict_proba(X[te_m])[:, 1]
        pred_s = (prob_s >= THR).astype(int)
        m = metric_block(y[te_m], pred_s, prob_s)
        rows.append({"experiment": f"train_{train_site}_eval_{eval_site}",
                     "train_site": train_site, "eval_site": eval_site,
                     "n_train": int(tr_m.sum()), "n_eval": m["n"],
                     "eval_anemic": m["n_anemic"], "threshold": THR,
                     **{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in m.items()}})
        # reverse-direction prevalence context (no training)
    site = pd.DataFrame(rows)
    # within-site references: same protocol, train on one site, eval same site (CV-free fit/eval split 80/20 is NOT used; we use OOF per site instead)
    for s in ("India", "Italy"):
        m = country == s
        p_in = pred[m]; y_in = y[m]; o_in = oof[m]
        mm = metric_block(y_in, p_in, o_in)
        site.loc[len(site)] = {"experiment": f"within_{s}_oof_reference",
                               "train_site": s, "eval_site": s,
                               "n_train": int(m.sum()), "n_eval": mm["n"],
                               "eval_anemic": mm["n_anemic"], "threshold": THR,
                               **{k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in mm.items()}}
    site.to_csv(RESULTS_DIR / "V4_SITE_ROBUSTNESS.csv", index=False)
    print("\n[1] site robustness:")
    print(site.to_string(index=False))

    # ---------------- 2. grouped-CV stability -------------------------------
    fold_tbl = pd.DataFrame(folds)
    fold_rows = []
    for i, (tr, va) in enumerate(StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=SEED).split(X, strat, groups)):
        fm = metric_block(y[va], pred[va], oof[va])
        fold_rows.append({"fold": i + 1, **{k: (round(v, 4) if isinstance(v, float) else v)
                                            for k, v in fm.items()}})
    fold_tbl = fold_tbl.merge(pd.DataFrame(fold_rows), on="fold")
    fold_tbl.to_csv(V4_DIR / "grouped_cv_folds.csv", index=False)
    pooled = metric_block(y, pred, oof)
    print("\n[2] grouped CV folds:")
    print(fold_tbl.to_string(index=False))
    print("pooled OOF:", {k: round(v, 4) for k, v in pooled.items()
                          if isinstance(v, float)})

    # ---------------- 3. quality predictability (leakage-safe) --------------
    correct = (pred == y).astype(int)
    Xq = np.nan_to_num(table[qc_cols].values.astype(np.float64),
                       nan=0.0, posinf=0.0, neginf=0.0)
    qc_models = {
        "LogisticRegression": LogisticRegression(C=0.3, class_weight="balanced",
                                                 max_iter=5000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=400, max_depth=None,
                                               min_samples_leaf=3, max_features=0.5,
                                               class_weight="balanced", n_jobs=1,
                                               random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=400, max_depth=None,
                                           min_samples_leaf=3, max_features=0.5,
                                           class_weight="balanced", n_jobs=1,
                                           random_state=SEED),
        "HistGB": HistGradientBoostingClassifier(learning_rate=0.1,
                                                 max_leaf_nodes=15, random_state=SEED),
    }
    qp_rows = []
    for name, est in qc_models.items():
        oof_c = np.full(len(y), np.nan)
        for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                           random_state=SEED).split(Xq, strat, groups):
            plq = Pipeline([("sc", StandardScaler()), ("clf", est)])
            plq.fit(Xq[tr], correct[tr])
            oof_c[va] = plq.predict_proba(Xq[va])[:, 1]
        assert not np.isnan(oof_c).any()
        auc = roc_auc_score(correct, oof_c)
        # PR-AUC via average precision
        from sklearn.metrics import average_precision_score
        pr = average_precision_score(correct, oof_c)
        pred_c = (oof_c >= 0.5).astype(int)
        qp_rows.append({
            "model": name, "roc_auc": round(auc, 4), "pr_auc": round(pr, 4),
            "balanced_accuracy": round(balanced_accuracy_score(correct, pred_c), 4),
            "precision": round(precision_score(correct, pred_c, zero_division=0), 4),
            "recall": round(recall_score(correct, pred_c, zero_division=0), 4),
            "specificity": round(float(np.mean(pred_c[correct == 0] == 0)), 4),
            "base_rate": round(float(correct.mean()), 4)})
        print(f"[3] correctness-prediction {name}: AUC={auc:.4f} PR-AUC={pr:.4f}")
    qp = pd.DataFrame(qp_rows)
    qp.to_csv(RESULTS_DIR / "V4_QUALITY_PREDICTABILITY.csv", index=False)

    # ---------------- 4. reject option (dev OOF only) ------------------------
    # QC score = HistGB correctness probability (best of the QC models above,
    # chosen by dev CV AUC — no test involvement)
    best_qc = qp.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    oof_c = np.full(len(y), np.nan)
    est = qc_models[best_qc]
    for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                       random_state=SEED).split(Xq, strat, groups):
        plq = Pipeline([("sc", StandardScaler()), ("clf", est)])
        plq.fit(Xq[tr], correct[tr])
        oof_c[va] = plq.predict_proba(Xq[va])[:, 1]
    rows = []
    for retain in [1.00, 0.95, 0.90, 0.85, 0.80]:
        thr_q = float(np.quantile(oof_c, 1 - retain))  # keep top-`retain` QC scores
        keep = oof_c >= thr_q
        if keep.sum() < 10 or len(set(y[keep])) < 2:
            continue
        m = metric_block(y[keep], pred[keep], oof[keep])
        rows.append({"retention": retain, "qc_threshold": round(thr_q, 4),
                     "coverage": round(float(keep.mean()), 4),
                     "rejected": int((~keep).sum()),
                     **{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in m.items()}})
    rej = pd.DataFrame(rows)
    rej.to_csv(RESULTS_DIR / "V4_REJECT_OPTION_RESULTS.csv", index=False)
    print(f"\n[4] reject option (QC model = {best_qc}):")
    print(rej[["retention", "coverage", "rejected", "accuracy", "sensitivity",
               "specificity", "f2"]].to_string(index=False))

    # ---------------- 5. quality strata (dev terciles on QC score) ----------
    strata = pd.qcut(oof_c, 3, labels=["low", "medium", "high"])
    rows = []
    for s in ("low", "medium", "high"):
        m = np.asarray(strata == s)
        mm = metric_block(y[m], pred[m], oof[m])
        rows.append({"stratum": s, "n": mm["n"], "anemic": mm["n_anemic"],
                     **{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in mm.items()
                        if k in ("accuracy", "sensitivity", "specificity",
                                 "f2", "roc_auc")}})
    strat_tbl = pd.DataFrame(rows)
    strat_tbl.to_csv(V4_DIR / "quality_strata.csv", index=False)
    print("\n[5] quality strata (dev terciles of QC score):")
    print(strat_tbl.to_string(index=False))

    # ---------------- 6. robustness ablation (controlled, dev only) ---------
    variants = {
        "baseline_v2": ("palpebral", "full", "clahe23", []),
        "no_clahe": ("palpebral", "full", "raw", []),
        "alt_roi_forniceal": ("forniceal", "full", "clahe23", []),
        "plus_quality": ("palpebral", "full", "clahe23", qc_cols),
        "plus_spatial": ("palpebral", "full", "clahe23",
                         [c for c in v3cols if c.startswith("qs_")]),
        "plus_quality_spatial": ("palpebral", "full", "clahe23", v3cols),
    }
    from joblib import Parallel, delayed as jd

    def run_variant(name, roi, mask, prep, extra):
        t = pd.read_csv(vs.FEATURES_DIR / f"v2_features_{roi}__{mask}__{prep}.csv")
        if extra:
            v3f = pd.read_csv(vs.FEATURES_DIR / "v3_quality_spatial_features.csv")
            t = t.merge(v3f[["patient_id"] + extra], on="patient_id", how="left")
        t = t[t.anemia_label.notna() & t.patient_id.isin(set(dev.patient_id))]
        t = t.reset_index(drop=True)
        yy, gg, st = vs.aligned_arrays(t)
        cols = [c for c in t.columns if c not in vs.NON_FEATURE_COLS]
        XX = np.nan_to_num(t[cols].values.astype(np.float64),
                           nan=0.0, posinf=0.0, neginf=0.0)
        oo = np.full(len(yy), np.nan)
        for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                           random_state=SEED).split(XX, st, gg):
            pl = build_pipe()
            pl.fit(XX[tr], yy[tr])
            oo[va] = pl.predict_proba(XX[va])[:, 1]
        thr = vs.best_f2_threshold(yy, oo)
        pp = (oo >= thr).astype(int)
        mm = metric_block(yy, pp, oo)
        return {"variant": name, "roi": roi, "mask": mask, "preprocessing": prep,
                "n_features": len(cols), "threshold": round(thr, 2),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in mm.items()
                   if k in ("accuracy", "balanced_accuracy", "sensitivity",
                            "specificity", "f1", "f2", "roc_auc")}}

    out = Parallel(n_jobs=3)(jd(run_variant)(n, *r) for n, r in variants.items())
    abl = pd.DataFrame(out)
    abl.to_csv(RESULTS_DIR / "V4_ROBUSTNESS_ABLATION.csv", index=False)
    print("\n[6] robustness ablation:")
    print(abl.to_string(index=False))

    # persist OOF artifacts for downstream docs/plots
    np.save(V4_DIR / "dev_oof_probs.npy", oof)
    np.save(V4_DIR / "dev_oof_qc_probs.npy", oof_c)
    pd.DataFrame({"patient_id": table.patient_id, "y": y, "oof_prob": oof,
                  "pred": pred, "correct": correct, "qc_prob": oof_c,
                  "country": country}).to_csv(V4_DIR / "dev_oof_table.csv",
                                              index=False)
    (V4_DIR / "summary.json").write_text(json.dumps({
        "site": rows[:2], "best_qc_model": str(best_qc),
        "pooled_oof": {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in pooled.items()}}, indent=2, default=str))
    print("\nV4 experiments complete -> results/v4/ + results/V4_*.csv")


if __name__ == "__main__":
    main()
