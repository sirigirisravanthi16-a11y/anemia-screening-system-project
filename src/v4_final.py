"""V4 closure — model decision, final freeze, reproducibility, interpretability.

Decision (evidence-based, dev-only): the V2/V3 HistGB configuration remains the
final research model; V4 contributes robustness evidence and a research
quality-control (reject-option) wrapper specification — decision category
"A + B" per V4_MODEL_DECISION.md. No new test evaluation is performed (the
locked test set is reporting-only; its official result is carried forward).

Outputs:
  results/V4_MODEL_DECISION.json        (machine-readable decision record)
  results/FINAL_MODEL_CONFIG.json       (final frozen configuration)
  results/final_model.joblib            (refit frozen pipeline, dev-only)
  results/FINAL_REPRODUCIBILITY.json    (filled after v4_repro_check-style run
                                         by src/final_repro_check.py)
  results/final_feature_importance.csv  (permutation importance, dev OOF-style)
  results/final_feature_importance.png
  results/paper/figures/*               (publication-quality figures)
  results/paper/tables/*                (paper-ready tables)
"""
from __future__ import annotations

import hashlib
import json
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import fbeta_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402

warnings.filterwarnings("ignore")

V4_DIR = RESULTS_DIR / "v4"
PAPER_T = RESULTS_DIR / "paper" / "tables"
PAPER_F = RESULTS_DIR / "paper" / "figures"
for d in (PAPER_T, PAPER_F):
    d.mkdir(parents=True, exist_ok=True)

PARAMS = {"lr": 0.1, "md": None, "mln": 15}
THR = 0.15


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k, n, z=1.959963985):
    p, denom = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(float(max(0, c - half)), 4), round(float(min(1, c + half)), 4)]


def build_pipe():
    return Pipeline([("sc", StandardScaler()),
                     ("clf", HistGradientBoostingClassifier(
                         max_depth=PARAMS["md"], learning_rate=PARAMS["lr"],
                         max_leaf_nodes=PARAMS["mln"], random_state=SEED))])


def main() -> None:
    dev, _ = vs.load_dev()
    table, base_cols, v3cols = v3x.load_merged(set(dev.patient_id))
    y, groups, strat = vs.aligned_arrays(table)
    oof = np.load(V4_DIR / "dev_oof_probs.npy")
    qc = np.load(V4_DIR / "dev_oof_qc_probs.npy")

    # ---------------- decision record ----------------
    abl = pd.read_csv(RESULTS_DIR / "V4_ROBUSTNESS_ABLATION.csv")
    site = pd.read_csv(RESULTS_DIR / "V4_SITE_ROBUSTNESS.csv")
    qp = pd.read_csv(RESULTS_DIR / "V4_QUALITY_PREDICTABILITY.csv")
    rej = pd.read_csv(RESULTS_DIR / "V4_REJECT_OPTION_RESULTS.csv")
    decision = {
        "decided_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "category": "A+B",
        "category_meaning": ("A: meaningful robustness evidence, no model improvement; "
                             "B: justified research quality-control mechanism "
                             "(reject-option wrapper, non-promotional)"),
        "evidence": {
            "baseline_remains_best_dev_f2": bool(
                abl.sort_values("f2", ascending=False).iloc[0].variant == "baseline_v2"),
            "robustness_ablation": abl.to_dict("records"),
            "site_transfer_collapses": {
                "india_to_italy_f2": float(site.iloc[0].f2),
                "italy_to_india_f2": float(site.iloc[1].f2)},
            "quality_predictability_verified": {
                "best_model": str(qp.sort_values("roc_auc", ascending=False).iloc[0].model),
                "best_auc": float(qp.roc_auc.max()),
                "v3_observation_072_reproduced": bool(qp.roc_auc.max() >= 0.70)},
            "reject_option_dev_only": rej.to_dict("records"),
        },
        "final_model": "V2/V3 HistGB baseline (unchanged)",
        "qc_wrapper": ("QC score = ExtraTrees correctness-probability (dev-CV AUC "
                       f"{qp.roc_auc.max():.3f}); thresholds are RESEARCH output only; "
                       "the deployed default reports quality status without rejecting"),
        "test_set_use": "none (locked test set not read in V4; reporting-only)",
    }
    (RESULTS_DIR / "V4_MODEL_DECISION.json").write_text(json.dumps(decision, indent=2, default=str))
    print("[decision] category A+B: baseline retained; QC wrapper specified (research-only)")

    # ---------------- final freeze ----------------
    import sklearn, xgboost, cv2, scipy  # noqa: E401
    dev_ids = sorted(table.patient_id)
    pipe = build_pipe()
    X = np.nan_to_num(table[base_cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    pipe.fit(X, y)
    joblib.dump({"pipeline": pipe, "threshold": THR,
                 "feature_cols": list(base_cols), "model_name": "HistGB",
                 "params": PARAMS, "version": "V4-final (= V2/V3 config)"},
                RESULTS_DIR / "final_model.joblib")

    v2t = json.loads((RESULTS_DIR / "final_v2_test_results.json").read_text())
    final_cfg = {
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": "EYES-DEFY classical-ML anemia screening (research)",
        "final_model_version": "V4-final (= frozen V2/V3 configuration)",
        "model": "HistGradientBoostingClassifier",
        "model_parameters": PARAMS,
        "feature_list": base_cols,
        "n_features": len(base_cols),
        "preprocessing": "clahe23", "roi": "palpebral", "mask": "full",
        "threshold": THR,
        "qc_behavior": ("research reject-option available: QC score from ExtraTrees "
                        "correctness model; default deployment reports quality "
                        "status; QC thresholds derived from dev OOF only"),
        "cv_protocol": "5-fold StratifiedGroupKFold(shuffle=True, random_state=42), patient-level",
        "random_seed": SEED,
        "dataset_version": "EYES-DEFY-ANEMIA; frozen split data/processed/splits/",
        "dev_subject_ids_sha256": hashlib.sha256(
            ",".join(dev_ids).encode()).hexdigest(),
        "code_hashes": {p: sha256_file(Path("src") / p) for p in
                        ["v2_search.py", "v3_extract_quality.py", "v3_experiments.py",
                         "v4_experiments.py", "v4_final.py"]},
        "official_test_result_source": "results/final_v2_test_results.json (frozen V2/V3 eval)",
        "official_test_metrics": {
            "n": 55, "accuracy": v2t["test_metrics"]["accuracy"],
            "accuracy_wilson95": v2t["confidence_intervals_95"]["accuracy"],
            "sensitivity": v2t["test_metrics"]["recall_sensitivity"],
            "sensitivity_wilson95": v2t["confidence_intervals_95"]["sensitivity"],
            "specificity": v2t["test_metrics"]["specificity"],
            "specificity_wilson95": v2t["confidence_intervals_95"]["specificity"],
            "f1": v2t["test_metrics"]["f1"], "f2": v2t["test_metrics"]["f2"],
            "roc_auc": v2t["test_metrics"]["roc_auc"],
            "tp": 20, "tn": 26, "fp": 6, "fn": 3},
        "external_validation": "not available (no independent dataset in project)",
        "notes": ("research screening model, not a medical diagnostic system; "
                  "no claims of clinical validity"),
    }
    (RESULTS_DIR / "FINAL_MODEL_CONFIG.json").write_text(json.dumps(final_cfg, indent=2))
    print(f"[freeze] FINAL_MODEL_CONFIG.json + final_model.joblib ({len(base_cols)} feats)")

    # ---------------- interpretability (dev-only permutation importance) ----
    skf = vs.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, strat, groups))
    imp = np.zeros(len(base_cols))
    for tr, va in splits:
        pl = build_pipe()
        pl.fit(X[tr], y[tr])
        pi = permutation_importance(
            pl, X[va], y[va], n_repeats=5, random_state=SEED,
            scoring=lambda m, X_, y_: fbeta_score(
                y_, (m.predict_proba(X_)[:, 1] >= THR).astype(int),
                beta=2.0, zero_division=0))
        imp += pi.importances_mean / len(splits)
    imp_df = (pd.DataFrame({"feature": base_cols, "importance_f2_drop": imp})
              .sort_values("importance_f2_drop", ascending=False).reset_index(drop=True))
    imp_df.to_csv(RESULTS_DIR / "final_feature_importance.csv", index=False)
    top = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.importance_f2_drop, color="steelblue")
    ax.set_xlabel("mean F2 drop under permutation (dev folds, n_repeats=5)")
    ax.set_title("Final model permutation importance (top 15, dev only)")
    fig.tight_layout()
    fig.savefig(PAPER_F / "feature_importance.png", dpi=200)
    fig.savefig(RESULTS_DIR / "final_feature_importance.png", dpi=200)
    plt.close(fig)
    print("[interp] top-10 features:")
    print(imp_df.head(10).to_string(index=False))

    # ---------------- paper figures ----------------
    # ROC (pooled dev OOF)
    fpr, tpr, _ = roc_curve(y, oof)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"dev OOF ROC-AUC={roc_auc_score(y, oof):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC — final model, development OOF (n={len(y)})")
    ax.legend()
    fig.tight_layout(); fig.savefig(PAPER_F / "roc_dev_oof.png", dpi=200); plt.close(fig)

    # confusion matrix (dev OOF at frozen threshold)
    pred = (oof >= THR).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    cm = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=20)
    ax.set_xticks([0, 1], ["pred non-anemic", "pred anemic"])
    ax.set_yticks([0, 1], ["actual non-anemic", "actual anemic"])
    ax.set_title(f"Development OOF confusion (n={len(y)}, thr={THR})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(PAPER_F / "confusion_dev_oof.png", dpi=200); plt.close(fig)

    # reject-option curve
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(rej.coverage, rej.accuracy, "o-", label="accuracy among retained")
    ax.plot(rej.coverage, rej.sensitivity, "s-", label="sensitivity among retained")
    ax.plot(rej.coverage, rej.specificity, "^-", label="specificity among retained")
    ax.set_xlabel("coverage (fraction retained)"); ax.set_ylabel("metric value")
    ax.set_ylim(0.6, 1.02)
    ax.set_title("Reject-option analysis (dev OOF only)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PAPER_F / "reject_option_curve.png", dpi=200); plt.close(fig)

    # site robustness bar chart
    fig, ax = plt.subplots(figsize=(5.5, 4))
    labels = ["India→Italy", "Italy→India", "India (OOF ref)", "Italy (OOF ref)"]
    vals = [site.iloc[0].roc_auc, site.iloc[1].roc_auc,
            site.iloc[2].roc_auc, site.iloc[3].roc_auc]
    ax.bar(labels, vals, color=["crimson", "crimson", "seagreen", "seagreen"])
    ax.set_ylim(0, 1); ax.set_ylabel("ROC-AUC")
    ax.set_title("Site transfer vs within-site reference (dev cohort)")
    ax.tick_params(axis="x", labelsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(PAPER_F / "site_robustness.png", dpi=200); plt.close(fig)

    # dataset class distribution
    fig, ax = plt.subplots(figsize=(5.5, 4))
    counts = pd.DataFrame({
        "cohort": ["dev", "dev", "test", "test"],
        "label": ["anemic", "non-anemic", "anemic", "non-anemic"],
        "n": [68, 94, 23, 32]})
    piv = counts.pivot(index="cohort", columns="label", values="n")
    piv.loc[["dev", "test"]].plot(kind="bar", ax=ax, rot=0, color=["#d95f02", "#7570b3"])
    ax.set_ylabel("subjects"); ax.set_title("Class distribution by cohort")
    for c in ax.containers:
        ax.bar_label(c, fontsize=9)
    fig.tight_layout(); fig.savefig(PAPER_F / "class_distribution.png", dpi=200); plt.close(fig)

    # ---------------- paper tables ----------------
    pd.DataFrame({
        "cohort": ["development", "locked test"],
        "n_subjects": [162, 55], "anemic": [68, 23], "non_anemic": [94, 32],
        "india": [71, 24], "italy": [91, 31],
        "anemia_prevalence": [round(68 / 162, 4), round(23 / 55, 4)],
    }).to_csv(PAPER_T / "table_dataset.csv", index=False)

    comp = pd.read_csv(RESULTS_DIR / "V1_V2_V3_COMPARISON.csv")
    comp.to_csv(PAPER_T / "table_v1_v2_v3_v4.csv", index=False)
    abl.to_csv(PAPER_T / "table_ablation.csv", index=False)
    pd.DataFrame([{
        "model": "HistGB (V2/V3/V4-final)", "threshold": THR,
        "test_accuracy": "0.8364 (46/55)", "test_accuracy_wilson95": "[0.7174, 0.9114]",
        "test_sensitivity": "0.8696", "test_sensitivity_wilson95": "[0.6787, 0.9546]",
        "test_specificity": "0.8125", "test_specificity_wilson95": "[0.6469, 0.9111]",
        "test_f1": "0.8163", "test_f2": "0.8475", "test_roc_auc": "0.9226",
        "tp": 20, "tn": 26, "fp": 6, "fn": 3, "n": 55,
    }]).to_csv(PAPER_T / "table_final_metrics.csv", index=False)
    site.to_csv(PAPER_T / "table_site_robustness.csv", index=False)
    rej.to_csv(PAPER_T / "table_quality_reject.csv", index=False)
    imp_df.head(20).to_csv(PAPER_T / "table_feature_importance.csv", index=False)
    pd.DataFrame({
        "limitation": [
            "single small dataset (217 usable subjects; 55-subject test set)",
            "wide Wilson CIs (accuracy 95% CI [71.7%, 91.1%])",
            "site/country imbalance (dev: 71 India vs 91 Italy) and prevalence imbalance",
            "acquisition/site differences (brightness, clipping, mask style)",
            "one missing-Hb subject excluded (italy_093)",
            "no external validation dataset available",
            "single ROI viewpoint ablated in depth (palpebral/full/clahe23)",
            "quality variables partially site-confounded",
            "test set now reporting-only; no further tuning possible",
        ],
        "impact": [
            "limits generalization evidence",
            "point estimates imprecise",
            "site-held-out performance collapses (F2 0.63 / 0.10)",
            "features may act as site proxies",
            "minor cohort reduction",
            "generalization unverified beyond this dataset",
            "other viewpoints unexplored at V3/V4 depth",
            "QC scores may encode site, not just quality",
            "future work needs new data",
        ]}).to_csv(PAPER_T / "table_limitations.csv", index=False)

    print("[paper] tables + figures written to results/paper/")
    print("V4 closure complete. FINAL_MODEL_CONFIG.json / final_model.joblib written.")


if __name__ == "__main__":
    main()
