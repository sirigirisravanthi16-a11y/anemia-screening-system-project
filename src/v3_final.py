"""V3 steps 3-5 — model selection (dev CV only), freeze, and ONE-SHOT test eval.

Selection rule (pre-declared in V3_MODEL_SELECTION.md, applied to dev OOF only):
  among configs with OOF recall >= 0.85 and OOF specificity >= 0.70,
  pick highest OOF F2; ties -> higher balanced accuracy, then smaller feature
  group (parsimony).

Because the rule is honest, the outcome here is data-driven: if no augmented
group beats the V2-equivalent baseline, the V3 candidate IS the baseline
configuration (re-validated under the V3 protocol) and the scientific finding
is "quality features did not improve dev-CV". The locked-test evaluation then
documents that candidate's generalization, without any tuning.

Outputs:
  results/v3/model_selection.json
  results/V3_LOCKED_CONFIG.json
  results/final_v3_model.joblib
  results/final_v3_test_results.json
  results/final_v3_confusion_matrix.png
  results/final_v3_test_errors.csv
  results/V1_V2_V3_COMPARISON.csv
  results/v3/threshold_sensitivity.csv
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402

warnings.filterwarnings("ignore")

V3_DIR = RESULTS_DIR / "v3"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> list:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(float(max(0.0, center - half)), 4),
            round(float(min(1.0, center + half)), 4)]


def build_locked_pipeline(params: dict) -> Pipeline:
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(max_depth=params["md"],
                                               learning_rate=params["lr"],
                                               max_leaf_nodes=params["mln"],
                                               random_state=SEED)),
    ])


def select_candidate(cv: pd.DataFrame) -> tuple[pd.Series, dict]:
    valid = cv.dropna(subset=["oof_f2"]).copy()
    sane = valid[(valid.oof_recall >= v3x.RECALL_FLOOR) &
                 (valid.oof_specificity >= v3x.SPEC_FLOOR)].copy()
    sane = sane.sort_values(["oof_f2", "oof_balanced_accuracy", "n_new_features"],
                            ascending=[False, False, True])
    best = sane.iloc[0]
    rule = {
        "rule": ("OOF recall >= 0.85 AND OOF specificity >= 0.70 -> max OOF F2; "
                 "ties -> max OOF balanced accuracy -> min n_new_features"),
        "recall_floor": v3x.RECALL_FLOOR, "specificity_floor": v3x.SPEC_FLOOR,
        "n_valid_configs": int(len(valid)), "n_sane_configs": int(len(sane)),
        "candidates_considered": int(len(sane)),
        "note": ("applied to DEVELOPMENT OOF metrics only; the locked test set "
                 "was not read during selection"),
    }
    return best, rule


def main() -> None:
    # ------------------------------------------------- selection (dev OOF only)
    cv = pd.read_csv(V3_DIR / "dev_cv_results.csv")
    best, rule = select_candidate(cv)
    print("[sel] selected:", best.experiment, best.model, best.selector,
          "k=", best.k, "thr=", best.threshold, "F2=", round(best.oof_f2, 4))
    print("[sel] best per experiment (dev OOF F2):")
    per_exp = cv.dropna(subset=["oof_f2"]).sort_values(
        "oof_f2", ascending=False).groupby("experiment").head(1)
    print(per_exp[["experiment", "model", "selector", "k", "oof_f2",
                   "oof_recall", "oof_specificity", "oof_roc_auc"]].to_string(index=False))
    baseline = cv[(cv.experiment == "A") & (cv.model == "HistGB") &
                  (cv.selector == "none") & (cv.k == 0)].iloc[0]
    augmented_better = per_exp[
        (per_exp.experiment != "A") & (per_exp.oof_f2 > baseline.oof_f2 + 1e-9)]
    quality_improves_dev = len(augmented_better) > 0

    # ------------------------------------------------- threshold sensitivity (dev)
    # recompute OOF probs of the selected config to scan the threshold grid
    dev, _ = vs.load_dev()
    table, base_cols, v3cols = v3x.load_merged(set(dev.patient_id))
    cols = base_cols if best.experiment == "A" else base_cols + v3cols
    y, groups, strat = vs.aligned_arrays(table)
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    assert list(table.patient_id) == list(dev.patient_id) or \
        set(table.patient_id) == set(dev.patient_id)
    params = json.loads(best.params)
    skf = vs.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, va in skf.split(X, strat, groups):
        pl = vs.build_pipeline(best.model, params, best.selector,
                               int(best.k) if best.k else 0, False)
        pl.fit(X[tr], y[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
    assert not np.isnan(oof).any()
    thr_rows = []
    for thr in np.arange(0.05, 0.96, 0.05):
        m = vs.metrics_at(y, oof, float(thr))
        thr_rows.append({"threshold": round(float(thr), 2), **{k: round(v, 4) for k, v in m.items()}})
    thr_tbl = pd.DataFrame(thr_rows)
    thr_tbl.to_csv(V3_DIR / "threshold_sensitivity.csv", index=False)
    thr_tbl.to_csv(RESULTS_DIR / "V3_THRESHOLD_SENSITIVITY.csv", index=False)

    # ------------------------------------------------- freeze
    import sklearn, xgboost, cv2, scipy  # noqa: E401
    dev_ids = sorted(table.patient_id)
    dev_hash = hashlib.sha256(",".join(dev_ids).encode()).hexdigest()
    feature_list = cols
    locked = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": "V3 quality-aware classical ML (ablation follow-up to V2)",
        "model": str(best.model),
        "model_parameters": params,
        "preprocessing": v3x.PREP, "roi": v3x.ROI, "mask_strategy": v3x.MASK,
        "feature_groups": {
            "G0_v2_baseline": len(base_cols),
            "image_quality": 13 if best.experiment in ("B", "D", "F") else 0,
            "roi_quality": 8 if best.experiment in ("C", "D", "F") else 0,
            "spatial_color": 24 if best.experiment in ("E", "F") else 0,
            "included_in_locked_model": (
                [] if best.experiment == "A" else
                (v3x.QUALITY if best.experiment == "B" else
                 v3x.MASKQ if best.experiment == "C" else
                 v3x.QUALITY + v3x.MASKQ if best.experiment == "D" else
                 v3x.SPATIAL if best.experiment == "E" else
                 v3x.QUALITY + v3x.MASKQ + v3x.SPATIAL)),
        },
        "n_features_total": len(cols),
        "exact_feature_list": feature_list,
        "feature_selector": str(best.selector),
        "selector_params": {"k": int(best.k)} if best.k else {"k": 0},
        "smote": False,
        "threshold": float(best.threshold),
        "threshold_selection": "F2-argmax on pooled development OOF probabilities (0.05-0.95 grid)",
        "cv_protocol": ("5-fold StratifiedGroupKFold, shuffle=True, random_state=42, "
                        "patient-level groups, dev cohort only"),
        "random_seed": SEED,
        "dataset_version": "EYES-DEFY-ANEMIA; frozen split data/processed/splits/{dev,test}_split.csv",
        "dev_subject_ids_sha256": dev_hash,
        "dev_subject_count": len(dev_ids),
        "dev_cv_metrics": {k: round(float(best[k]), 6) for k in
                           ["oof_accuracy", "oof_balanced_accuracy", "oof_precision",
                            "oof_recall", "oof_specificity", "oof_f1", "oof_f2",
                            "oof_roc_auc"]},
        "selection_rule": rule,
        "quality_features_improved_dev_cv": bool(quality_improves_dev),
        "code_hashes": {p: sha256_file(Path("src") / p) for p in
                        ["v2_search.py", "v3_extract_quality.py", "v3_experiments.py",
                         "v3_final.py"]},
        "software_versions": {"python": sys.version.split()[0],
                              "platform": platform.platform(),
                              "sklearn": sklearn.__version__,
                              "xgboost": xgboost.__version__,
                              "opencv": cv2.__version__,
                              "numpy": np.__version__, "pandas": pd.__version__,
                              "scipy": scipy.__version__, "joblib": joblib.__version__},
        "notes": ("Locked before any test evaluation. Research screening model, "
                  "not a medical diagnostic system."),
    }
    (RESULTS_DIR / "V3_LOCKED_CONFIG.json").write_text(json.dumps(locked, indent=2))

    pipe = build_locked_pipeline(params) if best.model == "HistGB" else None
    if pipe is None:
        # generic path (not expected under the current rule outcome, kept for completeness)
        pipe = vs.build_pipeline(best.model, params, best.selector,
                                 int(best.k) if best.k else 0, False)
    pipe.fit(X, y)
    joblib.dump({"pipeline": pipe, "threshold": float(best.threshold),
                 "feature_cols": list(cols), "locked_config": locked,
                 "experiment": str(best.experiment)},
                RESULTS_DIR / "final_v3_model.joblib")
    print(f"[freeze] V3_LOCKED_CONFIG.json + final_v3_model.joblib "
          f"({len(cols)} feats, thr {locked['threshold']})")

    # ------------------------------------------------- ONE-SHOT test eval
    test, _ = vs.load_dev()
    del test
    test = pd.read_csv(vs.TEST_CSV)
    test_ids = set(test.patient_id)
    ttable = pd.read_csv(vs.FEATURES_DIR /
                         f"v2_features_{v3x.ROI}__{v3x.MASK}__{v3x.PREP}.csv")
    v3f = pd.read_csv(vs.FEATURES_DIR / "v3_quality_spatial_features.csv")
    need = [c for c in v3cols]
    ttable = ttable.merge(v3f[["patient_id"] + need], on="patient_id", how="left")
    ttable = ttable[ttable.patient_id.isin(test_ids) & ttable.anemia_label.notna()]
    ttable = ttable.reset_index(drop=True)
    assert ttable.patient_id.is_unique and len(ttable) == 55
    ty = ttable["anemia_label"].values.astype(int)
    tX = np.nan_to_num(ttable[cols].values.astype(np.float64),
                       nan=0.0, posinf=0.0, neginf=0.0)
    thr = float(locked["threshold"])
    prob = pipe.predict_proba(tX)[:, 1]
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(ty, pred, labels=[0, 1]).ravel()
    n = len(ty)
    correct = int((pred == ty).sum())
    metrics = {
        "accuracy": accuracy_score(ty, pred),
        "balanced_accuracy": balanced_accuracy_score(ty, pred),
        "precision": precision_score(ty, pred, zero_division=0),
        "recall_sensitivity": recall_score(ty, pred, zero_division=0),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": f1_score(ty, pred, zero_division=0),
        "f2": fbeta_score(ty, pred, beta=2.0, zero_division=0),
        "roc_auc": roc_auc_score(ty, prob),
    }
    test_results = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "ONE-SHOT evaluation of the frozen V3 candidate on the untouched locked test set",
        "locked_config_summary": {"experiment": str(best.experiment),
                                  "model": str(best.model),
                                  "selector": str(best.selector), "k": int(best.k),
                                  "n_features": len(cols),
                                  "threshold": thr, "params": params},
        "test_set": {"n_subjects": n, "n_anemic": int(ty.sum()),
                     "n_non_anemic": int((ty == 0).sum()),
                     "country_counts": ttable.country.value_counts().to_dict()},
        "test_metrics": {k: round(float(v), 6) for k, v in metrics.items()},
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "counts": {"correct": correct, "incorrect": n - correct,
                   "correct_fraction": f"{correct}/{n}",
                   "accuracy_percent_exact": round(100.0 * correct / n, 2)},
        "accuracy_target": {"target": "test accuracy >= 0.90",
                            "correct_of_total": f"{correct}/{n}",
                            "percent": round(100.0 * correct / n, 2),
                            "achieved": bool(metrics["accuracy"] >= 0.90)},
        "confidence_intervals_95": {
            "method": "Wilson score interval",
            "accuracy": wilson_ci(correct, n),
            "sensitivity": wilson_ci(int(tp), int(tp + fn)),
            "specificity": wilson_ci(int(tn), int(tn + fp))},
        "limitations": ("single 55-subject holdout; wide CIs; research screening "
                        "model, not a medical diagnostic system; no post-hoc changes"),
    }
    (RESULTS_DIR / "final_v3_test_results.json").write_text(
        json.dumps(test_results, indent=2))
    print(f"[test] ONE-SHOT: acc={metrics['accuracy']:.4f} ({correct}/{n}) "
          f"F2={metrics['f2']:.4f} recall={metrics['recall_sensitivity']:.4f} "
          f"spec={metrics['specificity']:.4f} AUC={metrics['roc_auc']:.4f} "
          f"| TP={tp} TN={tn} FP={fp} FN={fn}")

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cm = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=22)
    ax.set_xticks([0, 1], ["pred non-anemic", "pred anemic"])
    ax.set_yticks([0, 1], ["actual non-anemic", "actual anemic"])
    ax.set_title(f"V3 final test confusion matrix (n={n}, thr={thr})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "final_v3_confusion_matrix.png", dpi=200)
    plt.close(fig)

    tmeta = test.set_index("patient_id")
    rows = []
    for pid, p, pr, ytrue in zip(ttable.patient_id, prob, pred, ty):
        rows.append({
            "subject_id": pid, "true_label": int(ytrue), "predicted_label": int(pr),
            "predicted_probability": round(float(p), 6),
            "classification": "correct" if int(pr) == int(ytrue) else "incorrect",
            "mask_area_frac": round(float(ttable.loc[ttable.patient_id == pid,
                                                     "mask_area_frac"].iloc[0]), 6),
            "blur_lapvar": round(float(ttable.loc[ttable.patient_id == pid,
                                                  "blur_lapvar"].iloc[0]), 6),
            "q_brightness_mean": round(float(ttable.loc[ttable.patient_id == pid,
                                                        "q_brightness_mean"].iloc[0]), 3),
            "qm_bbox_fill_ratio": round(float(ttable.loc[ttable.patient_id == pid,
                                                         "qm_bbox_fill_ratio"].iloc[0]), 4),
            "country": tmeta.loc[pid, "country"], "sex": tmeta.loc[pid, "sex"]})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "final_v3_test_errors.csv", index=False)
    print(f"[test] errors: {n - correct}/{n} -> results/final_v3_test_errors.csv")

    # ------------------------------------------------- V1/V2/V3 comparison
    v2 = json.loads((RESULTS_DIR / "final_v2_test_results.json").read_text())
    comp = pd.DataFrame([
        {"version": "V1", "model": "LogisticRegression",
         "metric_scope": "final test (n=55), recorded",
         "cv_f2": 0.932, "test_accuracy": 0.7818, "test_f2": 0.9055,
         "test_sensitivity": 1.0000, "test_specificity": 0.6250,
         "test_f1": 0.7797, "test_roc_auc": 0.8927, "test_threshold": 0.25},
        {"version": "V2", "model": "HistGradientBoosting",
         "metric_scope": "final test (n=55), one-shot locked",
         "cv_f2": 0.9270, "test_accuracy": v2["test_metrics"]["accuracy"],
         "test_f2": v2["test_metrics"]["f2"],
         "test_sensitivity": v2["test_metrics"]["recall_sensitivity"],
         "test_specificity": v2["test_metrics"]["specificity"],
         "test_f1": v2["test_metrics"]["f1"],
         "test_roc_auc": v2["test_metrics"]["roc_auc"],
         "test_threshold": v2["locked_config"]["threshold"]},
        {"version": "V3", "model": str(best.model),
         "metric_scope": "final test (n=55), one-shot locked",
         "cv_f2": round(float(best.oof_f2), 4),
         "test_accuracy": round(metrics["accuracy"], 4),
         "test_f2": round(metrics["f2"], 4),
         "test_sensitivity": round(metrics["recall_sensitivity"], 4),
         "test_specificity": round(metrics["specificity"], 4),
         "test_f1": round(metrics["f1"], 4),
         "test_roc_auc": round(metrics["roc_auc"], 4),
         "test_threshold": thr},
    ])
    comp.to_csv(RESULTS_DIR / "V1_V2_V3_COMPARISON.csv", index=False)
    print("[cmp] results/V1_V2_V3_COMPARISON.csv written")
    print(V3_DIR / "model_selection.json")


    sel_out = {
        "selected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": rule,
        "per_experiment_best": per_exp[["experiment", "model", "params", "selector",
                                        "k", "threshold", "oof_f2", "oof_recall",
                                        "oof_specificity", "oof_roc_auc",
                                        "oof_accuracy"]].to_dict("records"),
        "selected": {k: (str(v) if isinstance(v, str) else
                         (float(v) if isinstance(v, (int, float, np.floating)) else v))
                     for k, v in best.items()
                     if k in ("experiment", "model", "params", "selector", "k",
                              "threshold", "oof_f2", "oof_recall", "oof_specificity",
                              "oof_accuracy", "oof_roc_auc", "n_new_features")},
        "baseline_A_oof_f2": round(float(baseline.oof_f2), 6),
        "quality_features_improved_dev_cv": bool(quality_improves_dev),
        "interpretation": ("no augmented feature group improved pooled dev-OOF F2 "
                           "over the V2-equivalent baseline under the pre-declared "
                           "rule" if not quality_improves_dev else
                           "at least one augmented group improved pooled dev-OOF F2"),
        "threshold_sensitivity_file": "results/v3/threshold_sensitivity.csv",
    }
    (V3_DIR / "model_selection.json").write_text(json.dumps(sel_out, indent=2, default=str))
    print("model_selection.json written")


if __name__ == "__main__":
    main()
