# FINAL_VERSION_COMPARISON.md — What changed across V1→V4, and why (factual, not ranked)

Machine-readable table: `results/FINAL_VERSION_COMPARISON.csv` /
`results/FINAL_RESULTS.csv`. CV and test metrics are kept in separate columns
everywhere; F2 is never presented as accuracy.

| | V1 | V2 | V3 | V4 |
|---|---|---|---|---|
| Model | LogisticRegression (C=1, 20 MI feats) | HistGB (lr .1, ≤15 leaves) | same as V2 (baseline re-selected) | same as V2/V3 + research QC wrapper |
| Features | 92-base → 20 selected | 324 handcrafted | 324 (+45 tested, not selected) | 324 |
| ROI/viewpoint | palpebral, CLAHE | palpebral/full/clahe23 | palpebral/full/clahe23 | palpebral/full/clahe23 |
| Threshold | 0.25 | 0.15 | 0.15 | 0.15 |
| Dev-CV F2 | 0.932 ± 0.030 | 0.9270 | 0.9270 | 0.9270 |
| Test accuracy | 0.7818 | **0.8364** | 0.8364 | 0.8364 (official, from frozen eval) |
| Test F2 | 0.9055 | 0.8475 | 0.8475 | 0.8475 |
| Test sensitivity | 1.0000 | 0.8696 | 0.8696 | 0.8696 |
| Test specificity | 0.6250 | 0.8125 | 0.8125 | 0.8125 |
| Test ROC-AUC | 0.8927 | 0.9226 | 0.9226 | 0.9226 |

## What changed and why

- **V1 → V2**: replaced the small feature set with 324 expanded handcrafted
  statistics and ran a staged, leakage-safe search (13,590 configs). Changed
  because V1's colour subset was thin; effect: accuracy +5.5 pp, specificity
  +18.8 pp, ROC-AUC +0.030 on test, at the cost of recall (1.000 → 0.870) — a
  threshold-posture change, not a pure improvement.
- **V2 → V3**: added 45 quality/spatial features and ran a 288-config ablation
  under one protocol. **Negative result**: no group beat the baseline on dev-OOF
  F2; the pre-declared rule re-selected the baseline, so the test outcome is
  identical by construction.
- **V3 → V4**: no model change (evidence-based decision A+B). Added robustness
  evidence (site transfer collapses: F2 0.625/0.096 cross-site vs 0.955/0.843
  within-site), verified the quality-correctness signal (AUC 0.755), and
  specified a research QC/reject-option wrapper (accuracy among retained 0.877 →
  0.923 at 79.6% coverage, dev only).

## Which experiments were negative

- V3: quality/spatial augmentation did not improve dev-CV F2 (all six groups).
- V4: no robustness alternative (no-CLAHE, forniceal ROI, +quality, +spatial,
  +both) beat the baseline.
- V4: the pipeline is not site-robust in its current form.
- ≥90% test accuracy was never achieved (83.64%).

## What was ultimately retained, and why

The V2 configuration, because (a) it has the best pooled dev-OOF F2 under the
one protocol used for all comparisons, (b) V3/V4 alternatives were strictly worse
on that metric, and (c) re-freezing a new configuration without any remaining
untouched test data would produce an unevaluable claim. The QC wrapper is
additive decision support, not a model change.
