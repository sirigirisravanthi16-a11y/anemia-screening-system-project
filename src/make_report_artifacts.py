"""Aggregate experiment matrix, generate plots, and build the baseline comparison table."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import RocCurveDisplay

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402

warnings.filterwarnings("ignore")


def main() -> None:
    # ---------- experiment matrix aggregation ----------
    cv = pd.read_csv(RESULTS_DIR / "cv_results.csv")
    best_per_group = (cv.sort_values("cv_F2_mean", ascending=False)
                      .groupby(["roi", "experiment", "model"], as_index=False)
                      .first()[["roi", "experiment", "model", "preprocess", "k_features",
                                "params", "cv_F2_mean", "cv_F2_std", "cv_F1_mean",
                                "cv_acc_mean"]])
    best_per_group.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # best config per feature experiment (any ROI), for the A..I table
    per_exp = (best_per_group.sort_values("cv_F2_mean", ascending=False)
               .groupby("experiment", as_index=False).first())
    per_exp.to_csv(RESULTS_DIR / "experiment_matrix_best.csv", index=False)
    print("Best config per feature experiment (A..H):")
    print(per_exp[["experiment", "roi", "preprocess", "model", "cv_F2_mean", "cv_F1_mean"]]
          .round(4).to_string(index=False))

    # best per ROI
    per_roi = (best_per_group.sort_values("cv_F2_mean", ascending=False)
               .groupby("roi", as_index=False).first())
    per_roi.to_csv(RESULTS_DIR / "roi_comparison_best.csv", index=False)
    print("\nBest config per ROI:")
    print(per_roi[["roi", "preprocess", "experiment", "model", "cv_F2_mean"]].round(4).to_string(index=False))

    # ---------- plots ----------
    plots = RESULTS_DIR / "plots"
    plots.mkdir(exist_ok=True)

    # 1. confusion matrix heatmap
    cm = pd.read_csv(RESULTS_DIR / "confusion_matrices" / "final_model.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks([0, 1], ["pred non-anemic", "pred anemic"])
    ax.set_yticks([0, 1], ["actual non-anemic", "actual anemic"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
    ax.set_title("Final locked model — test set")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(plots / "confusion_matrix_final.png", dpi=150)
    plt.close(fig)

    # 2. CV F2 by experiment (best per group, box across ROI/model)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    order = ["A_rgb", "B_hsv", "C_lab", "D_rgb_hsv", "E_rgb_lab", "F_hsv_lab",
             "G_rgb_hsv_lab", "H_all"]
    data = [best_per_group.loc[best_per_group.experiment == e, "cv_F2_mean"] for e in order]
    ax.boxplot(data, tick_labels=[e.split("_", 1)[1] for e in order])
    ax.set_ylabel("best CV F2 (any ROI/model)")
    ax.set_title("CV F2 by feature-set experiment")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "cv_f2_by_experiment.png", dpi=150)
    plt.close(fig)

    # 3. feature importance bar
    imp = pd.read_csv(RESULTS_DIR / "feature_importance" / "final_model_perm_importance.csv")
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(top.feature, top.importance_mean, xerr=top.importance_std, color="#4c72b0")
    ax.set_xlabel("permutation importance (F2 drop, test set, descriptive)")
    ax.set_title("Top features associated with model prediction")
    fig.tight_layout()
    fig.savefig(plots / "feature_importance_final.png", dpi=150)
    plt.close(fig)

    # 4. holdout-seed sensitivity
    sens = pd.read_csv(RESULTS_DIR / "test_sensitivity_multiseed.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.bar([str(s) for s in sens.seed], sens.F2, color="#dd8452")
    ax.axhline(sens.F2.mean(), ls="--", c="k", lw=1,
               label=f"mean {sens.F2.mean():.3f}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("holdout seed (sensitivity analysis)")
    ax.set_ylabel("test F2")
    ax.legend()
    ax.set_title("Seed sensitivity of the locked pipeline")
    fig.tight_layout()
    fig.savefig(plots / "holdout_seed_sensitivity.png", dpi=150)
    plt.close(fig)

    # 5. baseline comparison table artifact
    test = json.load(open(RESULTS_DIR / "test_results.json"))
    comp = pd.DataFrame([
        {
            "method": "Colour-feature classical ML (EYES-DEFY authors' pipeline)",
            "dataset": "EYES-DEFY-ANEMIA (authors' own eval)",
            "feature_type": "colour features from segmented conjunctiva",
            "metric": "F2",
            "published_result": 0.864,
            "our_result": "",
            "evaluation_protocol": "PUBLISHED — Dimauro et al. 2023, BSPC 81:104489 (F2, not accuracy)",
        },
        {
            "method": f"OUR: {test['lock']['model']} + MI-selected {test['lock']['k_features']} features",
            "dataset": "EYES-DEFY-ANEMIA (217 usable subjects)",
            "feature_type": "handcrafted RGB/HSV/Lab + ratios/gray/spatial",
            "metric": "F2",
            "published_result": "",
            "our_result": round(test["test"]["F2"], 4),
            "evaluation_protocol": ("OUR EXPERIMENT — patient-level stratified holdout "
                                    f"(seed 42), 5-fold group CV, test n={test['test']['n_test']}, "
                                    "single locked evaluation"),
        },
        {
            "method": "OUR: same model, 5 holdout seeds",
            "dataset": "EYES-DEFY-ANEMIA (217 usable subjects)",
            "feature_type": "same",
            "metric": "F2",
            "published_result": "",
            "our_result": f"{sens.F2.mean():.4f} ± {sens.F2.std():.4f}",
            "evaluation_protocol": "OUR EXPERIMENT — holdout-seed sensitivity analysis",
        },
    ])
    comp.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)
    print("\nbaseline_comparison.csv written; plots in results/plots/")


if __name__ == "__main__":
    import json
    main()
