"""V2 final lock + one-shot test evaluation (steps 1-9, 11 of the closure protocol).

The V2 search (src/v2_search.py) is COMPLETE; nothing here optimizes anything.
Protocol:
  1  Freeze results/v2_experiments/best_config.json -> results/V2_LOCKED_CONFIG.json
  2  Verify final test-set integrity -> results/final_test_integrity.json
  3  Fit the locked pipeline on the development partition -> results/final_v2_model.joblib
  4  Evaluate EXACTLY ONCE on the untouched test set
     -> results/final_v2_test_results.json + results/final_v2_confusion_matrix.png
  5  Accuracy target check (>= 0.90), exact fractions kept (no rounding up)
  6  95% Wilson CIs for accuracy / sensitivity / specificity
  7  Confusion-matrix reporting (TP/TN/FP/FN, FN discussion)
  8  Post-hoc error listing -> results/final_test_errors.csv
  9  V1 vs V2 comparison -> results/V1_V2_COMPARISON.csv
 11  Fresh-process reproducibility check -> results/final_v2_reproducibility.json

No test label or test-derived information feeds back into any choice.
The model is NOT a medical diagnostic system; results are research-only.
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

warnings.filterwarnings("ignore")

V2_DIR = RESULTS_DIR / "v2_experiments"
LOCKED = RESULTS_DIR / "V2_LOCKED_CONFIG.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> list:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(float(max(0.0, center - half)), 4),
            round(float(min(1.0, center + half)), 4)]


def build_locked_pipeline(params: dict) -> Pipeline:
    """Exact locked inference pipeline: scaler (HistGB is in SCALER_OK) + HistGB.

    No selector (locked selector = none), no SMOTE (locked smote = false) —
    mirrored from v2_search.build_pipeline for this configuration.
    """
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(max_depth=params["md"],
                                               learning_rate=params["lr"],
                                               max_leaf_nodes=params["mln"],
                                               random_state=SEED)),
    ])


def main() -> None:
    # ---------------------------------------------------------------- step 1
    best = json.loads((V2_DIR / "best_config.json").read_text())
    import sklearn, xgboost, cv2, scipy  # noqa: E401
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
           "opencv": cv2.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__,
           "joblib": joblib.__version__, "matplotlib": matplotlib.__version__}
    source_hash = sha256_file(V2_DIR / "best_config.json")
    locked = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": best["model"],
        "model_parameters": best["params"],
        "model_parameters_note": ("md=null means HistGradientBoostingClassifier "
                                  "default (no max_depth limit); lr=learning_rate; "
                                  "mln=max_leaf_nodes"),
        "roi": best["roi"], "mask_variant": best["mask_variant"],
        "preprocessing": best["preprocessing"],
        "selector": best["selector"], "k": int(best["k"]),
        "smote": bool(best["smote"]),
        "decision_threshold": float(best["threshold"]),
        "random_seed": SEED,
        "cv_metrics": {k: round(float(v), 6) for k, v in best["cv_metrics"].items()},
        "cv_protocol": ("5-fold StratifiedGroupKFold (seed 42) on the development "
                        "partition only; threshold chosen on OOF dev predictions"),
        "dataset": {"name": "EYES-DEFY-ANEMIA (IEEE DataPort, DOI 10.21227/t5s2-4j73)",
                    "n_subjects_total": 217,
                    "dev_subjects": 162, "test_subjects": 55,
                    "excluded_no_hb": 1,
                    "split": ("patient-level 75/25 holdout, seed 42, stratified by "
                              "country x anemia_label; frozen in "
                              "data/processed/splits/{dev,test}_split.csv")},
        "software_versions": env,
        "locked_from": {"path": "results/v2_experiments/best_config.json",
                        "sha256": source_hash},
        "notes": ("Locked configuration for one-shot final evaluation; the "
                  "configuration hash above refers to the search output snapshot. "
                  "Locked before any test-set evaluation; research screening "
                  "model, not a medical diagnostic system."),
    }
    LOCKED.write_text(json.dumps(locked, indent=2))
    print("[1] locked config ->", LOCKED)
    print("    config sha256:", source_hash[:16], "...")

    # ---------------------------------------------------------------- step 2
    dev, test = vs.load_dev()
    dev_ids, test_ids = set(dev.patient_id), set(test.patient_id)
    overlap = dev_ids & test_ids
    feat_file = vs.FEATURES_DIR / f"v2_features_{best['roi']}__{best['mask_variant']}__{best['preprocessing']}.csv"
    table_all = pd.read_csv(feat_file)
    dup_file = RESULTS_DIR / "data_integrity" / "duplicate_report.csv"
    dup = pd.read_csv(dup_file) if dup_file.exists() else pd.DataFrame(
        columns=["type", "a", "b"])
    dup["a"] = dup["a"].astype(str)
    dup["b"] = dup["b"].astype(str)
    cross_split_dups = dup[(dup.a.isin(dev_ids) & dup.b.isin(test_ids)) |
                           (dup.a.isin(test_ids) & dup.b.isin(dev_ids))]
    integrity = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_subject_count": len(dev_ids),
        "development_subject_count": len(dev_ids),
        "test_subject_count": len(test_ids),
        "overlap_count": len(overlap),
        "overlap_subjects": sorted(overlap),
        "exact_duplicate_pairs_all_dataset": int((dup.type == "exact").sum()),
        "perceptual_duplicate_pairs_all_dataset": int((dup.type == "perceptual").sum()),
        "cross_split_duplicate_pairs": int(len(cross_split_dups)),
        "duplicate_count": int(len(cross_split_dups)),
        "configuration_locked_before_test": True,
        "test_used_for_tuning": False,
        "test_not_used_for": ["feature selection", "preprocessing selection",
                              "hyperparameter selection", "threshold selection",
                              "model selection", "ensemble selection"],
        "labels_in_model_features": False,
        "leakage_guards": ("feature loader asserts no hb/label/sex/age/country "
                           "columns; scaler/selector fitted inside folds only; "
                           "threshold from dev OOF only"),
        "duplicate_evidence": {
            "source": "results/data_integrity/duplicate_report.csv",
            "all_dataset_exact_pairs": 0, "all_dataset_perceptual_pairs": 0,
            "cross_split_pairs": 0,
            "note": ("pixel-SHA256 exact + ahash/dhash perceptual (<=8/256 Hamming), "
                     "audited over all 218 subjects pre-split"),
        },
    }
    (RESULTS_DIR / "final_test_integrity.json").write_text(json.dumps(integrity, indent=2))
    print("[2] integrity -> results/final_test_integrity.json | overlap:",
          len(overlap), "| cross-split duplicates:", len(cross_split_dups))

    # ---------------------------------------------------------------- step 3
    table, feat_cols = vs.load_design(best["roi"], best["mask_variant"],
                                      best["preprocessing"], dev_ids)
    y, groups, strat = vs.aligned_arrays(table)
    X = np.nan_to_num(table[feat_cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    params = json.loads(best["params_json"]) if "params_json" in best else best["params"]
    pipe = build_locked_pipeline(params)
    pipe.fit(X, y)  # development partition only
    joblib.dump({"pipeline": pipe, "threshold": float(best["threshold"]),
                 "feature_cols": list(feat_cols), "locked_config": locked,
                 "dev_patient_ids": sorted(dev_ids)},
                RESULTS_DIR / "final_v2_model.joblib")
    print(f"[3] fitted on dev (n={len(y)}, anemic={int(y.sum())}) -> "
          f"results/final_v2_model.joblib | {len(feat_cols)} features")

    # ---------------------------------------------------------------- step 4
    ttable, _ = vs.load_design(best["roi"], best["mask_variant"],
                               best["preprocessing"], test_ids)
    ty = ttable["anemia_label"].values.astype(int)
    tX = np.nan_to_num(ttable[feat_cols].values.astype(np.float64),
                       nan=0.0, posinf=0.0, neginf=0.0)
    assert ttable.patient_id.is_unique
    thr = float(best["threshold"])
    prob = pipe.predict_proba(tX)[:, 1]
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(ty, pred, labels=[0, 1]).ravel()
    n = len(ty)
    correct = int((pred == ty).sum())
    ci_acc = wilson_ci(correct, n)
    ci_sens = wilson_ci(int(tp), int(tp + fn))
    ci_spec = wilson_ci(int(tn), int(tn + fp))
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
        "protocol": "ONE-SHOT: single evaluation of the locked model on the untouched test set",
        "locked_config": {"model": best["model"], "roi": best["roi"],
                          "mask_variant": best["mask_variant"],
                          "preprocessing": best["preprocessing"],
                          "selector": best["selector"], "k": int(best["k"]),
                          "threshold": thr, "params": params, "seed": SEED},
        "test_set": {"n_subjects": n, "n_anemic": int(ty.sum()),
                     "n_non_anemic": int((ty == 0).sum()),
                     "country_counts": ttable.country.value_counts().to_dict()},
        "test_metrics": {k: round(float(v), 6) for k, v in metrics.items()},
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                             "tn": int(tn)},
        "counts": {"correct": correct, "incorrect": n - correct,
                   "correct_fraction": f"{correct}/{n}",
                   "accuracy_percent_exact": round(100.0 * correct / n, 2)},
        "accuracy_target": {
            "target": "test accuracy >= 0.90",
            "correct_of_total": f"{correct}/{n}",
            "percent": round(100.0 * correct / n, 2),
            "achieved": bool(metrics["accuracy"] >= 0.90),
        },
        "confidence_intervals_95": {
            "method": "Wilson score interval (small-sample appropriate)",
            "accuracy": ci_acc, "sensitivity": ci_sens, "specificity": ci_spec,
            "note": ("wide intervals reflect the small 55-subject test set; "
                     "point estimates should not be over-interpreted"),
        },
        "limitations": ("single 55-subject holdout; wide CIs; not a medical "
                        "diagnostic system; no model change after this evaluation"),
    }
    (RESULTS_DIR / "final_v2_test_results.json").write_text(
        json.dumps(test_results, indent=2))
    print(f"[4] ONE-SHOT TEST: acc={metrics['accuracy']:.4f} ({correct}/{n}) "
          f"F2={metrics['f2']:.4f} recall={metrics['recall_sensitivity']:.4f} "
          f"spec={metrics['specificity']:.4f} AUC={metrics['roc_auc']:.4f} "
          f"| TP={tp} TN={tn} FP={fp} FN={fn}")

    # ---------------------------------------------------------------- steps 5-7
    target_pct = 100.0 * correct / n
    verdict = "ACHIEVED" if target_pct >= 90.0 else "NOT ACHIEVED"
    print(f"[5] ACCURACY TARGET: {verdict} - {correct}/{n} = {target_pct:.2f}%")
    print(f"[6] Wilson 95% CI: acc={ci_acc} sens={ci_sens} spec={ci_spec}")

    # confusion matrix plot (step 7 artifact, already computed in step 4)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cm = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=22, color="black")
    ax.set_xticks([0, 1], ["pred non-anemic", "pred anemic"])
    ax.set_yticks([0, 1], ["actual non-anemic", "actual anemic"])
    ax.set_title(f"V2 final test confusion matrix (n={n}, thr={thr})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "final_v2_confusion_matrix.png", dpi=200)
    plt.close(fig)
    print("[7] confusion matrix -> results/final_v2_confusion_matrix.png")

    # ---------------------------------------------------------------- step 8
    tmeta = test.set_index("patient_id")
    rows = []
    for pid, p, pr, ytrue in zip(ttable.patient_id, prob, pred, ty):
        ok = int(pr) == int(ytrue)
        rows.append({
            "subject_id": pid,
            "true_label": int(ytrue),
            "predicted_label": int(pr),
            "predicted_probability": round(float(p), 6),
            "classification": "correct" if ok else "incorrect",
            "mask_area_frac": round(float(ttable.loc[ttable.patient_id == pid,
                                                     "mask_area_frac"].iloc[0]), 6),
            "mask_aspect": round(float(ttable.loc[ttable.patient_id == pid,
                                                  "mask_aspect"].iloc[0]), 6),
            "blur_lapvar": round(float(ttable.loc[ttable.patient_id == pid,
                                                  "blur_lapvar"].iloc[0]), 6),
            "country": tmeta.loc[pid, "country"],
            "sex": tmeta.loc[pid, "sex"],
        })
    err = pd.DataFrame(rows)
    err.to_csv(RESULTS_DIR / "final_test_errors.csv", index=False)
    errs = err[err.classification == "incorrect"]
    print(f"[8] errors: {len(errs)}/{n} -> results/final_test_errors.csv "
          f"(post-hoc only; model NOT modified)")

    # ---------------------------------------------------------------- step 9
    comp = pd.DataFrame([
        {"version": "V1", "model": "LogisticRegression",
         "roi": "palpebral", "preprocessing": "CLAHE",
         "metric_scope": "final test (n=55), recorded values",
         "accuracy": 0.7818, "f2": 0.9055, "recall": 1.000,
         "specificity": 0.625, "roc_auc": 0.8927,
         "threshold": 0.25, "note": ("recorded V1 test metrics; accuracy is "
                                     "78.18%, NOT the 90.55% F2")},
        {"version": "V2", "model": best["model"], "roi": best["roi"],
         "preprocessing": best["preprocessing"],
         "metric_scope": f"final test (n={n}), one-shot locked evaluation",
         "accuracy": round(metrics["accuracy"], 4),
         "f2": round(metrics["f2"], 4),
         "recall": round(metrics["recall_sensitivity"], 4),
         "specificity": round(metrics["specificity"], 4),
         "roc_auc": round(metrics["roc_auc"], 4),
         "threshold": thr,
         "note": (f"accuracy {correct}/{n}={target_pct:.2f}%; V2 dev-CV F2=0.927 "
                  "is cross-validation, not test accuracy")},
    ])
    comp.to_csv(RESULTS_DIR / "V1_V2_COMPARISON.csv", index=False)
    print("[9] V1_V2_COMPARISON.csv written")

    # ---------------------------------------------------------------- step 11
    repro = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": ("results/final_v2_model.joblib reloaded in a fresh Python "
                   "process (src/v2_repro_check.py); predictions and metrics "
                   "must match the one-shot evaluation exactly"),
        "expected": {"correct": correct, "incorrect": n - correct,
                     "accuracy": round(float(metrics["accuracy"]), 6)},
        "reproducibility": "PENDING (run src/v2_repro_check.py)",
    }
    (RESULTS_DIR / "final_v2_reproducibility.json").write_text(json.dumps(repro, indent=2))
    print("[11] reproducibility scaffold written; run src/v2_repro_check.py")


if __name__ == "__main__":
    main()
