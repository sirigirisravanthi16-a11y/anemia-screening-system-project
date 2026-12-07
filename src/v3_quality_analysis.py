"""V3 step 2 — quality-feature descriptive analysis, DEVELOPMENT cohort only.

Compares quality/spatial feature distributions:
  - anemic vs non-anemic (point-biserial r + Mann-Whitney U p)
  - correctly vs incorrectly classified (V2-equivalent baseline OOF)
  - positive vs negative predictions (V2-equivalent baseline OOF)
  - India vs Italy subgroup diagnostics (site confounding investigation only;
    country is NOT a predictive feature anywhere in V3)

Outputs: results/v3/quality_analysis/ (CSV tables + PNG plots) and the numbers
used by V3_QUALITY_ANALYSIS.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402

OUT = RESULTS_DIR / "v3" / "quality_analysis"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    dev, _ = vs.load_dev()
    table, base_cols, v3cols = v3x.load_merged(set(dev.patient_id))
    y = table["anemia_label"].values.astype(int)
    qcols = [c for c in v3cols if c.startswith(("q_", "qm_"))]
    scols = [c for c in v3cols if c.startswith("qs_")]

    # ---- 1. anemic vs non-anemic ----
    rows = []
    for c in v3cols:
        x = table[c].values.astype(float)
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0
        p = float(mannwhitneyu(x[y == 1], x[y == 0]).pvalue)
        rows.append({"feature": c, "group": ("image_quality" if c in qcols and c.startswith("q_")
                                             else "roi_quality" if c.startswith("qm_") else "spatial"),
                     "pointbiserial_r": round(r, 4), "mwu_p": round(p, 5),
                     "mean_anemic": round(float(x[y == 1].mean()), 3),
                     "mean_non_anemic": round(float(x[y == 0].mean()), 3)})
    lab = pd.DataFrame(rows).sort_values("pointbiserial_r", key=abs, ascending=False)
    lab.to_csv(OUT / "label_associations.csv", index=False)

    # ---- 2/3. correctness & prediction-group differences via baseline OOF ----
    cv = pd.read_csv(RESULTS_DIR / "v3" / "dev_cv_results.csv")
    a = cv[(cv.experiment == "A") & (cv.model == "HistGB") &
           (cv.selector == "none") & (cv.k == 0)].iloc[0]
    thr = float(a.threshold)
    cols = base_cols
    X = np.nan_to_num(table[cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    yy, groups, strat = vs.aligned_arrays(table)
    skf = vs.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(yy), np.nan)
    for tr, va in skf.split(X, strat, groups):
        pl = vs.build_pipeline("HistGB", {"lr": 0.1, "md": None, "mln": 15},
                               "none", 0, False)
        pl.fit(X[tr], yy[tr])
        oof[va] = pl.predict_proba(X[va])[:, 1]
    pred = (oof >= thr).astype(int)
    correct = (pred == yy)
    assert (pred == yy).mean() == a.oof_accuracy  # reproducible baseline

    rows = []
    for c in v3cols:
        x = table[c].values.astype(float)
        pc = float(mannwhitneyu(x[correct], x[~correct]).pvalue)
        pp = float(mannwhitneyu(x[pred == 1], x[pred == 0]).pvalue)
        auc_c = roc_auc_score(correct.astype(int), x)
        rows.append({"feature": c,
                     "mean_correct": round(float(x[correct].mean()), 3),
                     "mean_incorrect": round(float(x[~correct].mean()), 3),
                     "mwu_p_correct_vs_incorrect": round(pc, 5),
                     "auc_predicting_correctness": round(auc_c, 4),
                     "mean_pred_pos": round(float(x[pred == 1].mean()), 3),
                     "mean_pred_neg": round(float(x[pred == 0].mean()), 3),
                     "mwu_p_pos_vs_neg": round(pp, 5)})
    err = pd.DataFrame(rows)
    err["abs_diff_correct_incorrect"] = (err.mean_correct - err.mean_incorrect).abs()
    err = err.sort_values("mwu_p_correct_vs_incorrect")
    err.to_csv(OUT / "error_prediction_associations.csv", index=False)

    # ---- 4. country subgroup diagnostics (descriptive only) ----
    cc = table.country.values
    rows = []
    for c in qcols + scols:
        x = table[c].values.astype(float)
        p = float(mannwhitneyu(x[cc == "India"], x[cc == "Italy"]).pvalue)
        d = (x[cc == "India"].mean() - x[cc == "Italy"].mean()) / (x.std() + 1e-12)
        rows.append({"feature": c, "mean_india": round(float(x[cc == "India"].mean()), 3),
                     "mean_italy": round(float(x[cc == "Italy"].mean()), 3),
                     "cohens_d_india_minus_italy": round(float(d), 3),
                     "mwu_p": round(p, 6)})
    country = pd.DataFrame(rows).sort_values("cohens_d_india_minus_italy", key=abs,
                                             ascending=False)
    country.to_csv(OUT / "country_differences.csv", index=False)

    # ---- plots ----
    top8 = lab.head(8).feature.tolist()
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for ax, c in zip(axes.ravel(), top8):
        for lbl, vals in [(1, table[c][y == 1]), (0, table[c][y == 0])]:
            ax.hist(vals, bins=20, alpha=0.55, label=f"{'anemic' if lbl else 'non-anemic'} (n={len(vals)})")
        ax.set_title(c, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("V3 top-|r| features: anemic vs non-anemic (dev cohort, n=162)")
    fig.tight_layout()
    fig.savefig(OUT / "label_associations_top8.png", dpi=160)
    plt.close(fig)

    show = ["qs_q4_rgb_std", "qs_q4_lab_b_mean", "q_brightness_mean",
            "qm_bbox_fill_ratio"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, c in zip(axes, show):
        ax.hist(table[c][cc == "India"], bins=20, alpha=0.55, label="India")
        ax.hist(table[c][cc == "Italy"], bins=20, alpha=0.55, label="Italy")
        ax.set_title(c, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Country subgroup diagnostics (site confounding investigation only)")
    fig.tight_layout()
    fig.savefig(OUT / "country_distributions.png", dpi=160)
    plt.close(fig)

    # ---- console summary ----
    print("top-10 label associations:")
    print(lab.head(10).to_string(index=False))
    n_sig_err = int((err.mwu_p_correct_vs_incorrect < 0.05).sum())
    print(f"\nfeatures separating correct vs incorrect (p<0.05): {n_sig_err}/{len(err)}")
    print(err.head(8)[["feature", "mean_correct", "mean_incorrect",
                       "mwu_p_correct_vs_incorrect", "auc_predicting_correctness"]].to_string(index=False))
    n_sig_c = int((country.mwu_p < 0.05).sum())
    print(f"\nfeatures differing by country (p<0.05): {n_sig_c}/{len(country)}")
    print(country.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
