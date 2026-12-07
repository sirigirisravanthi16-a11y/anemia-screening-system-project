# V4_QUALITY_PREDICTABILITY.md — Can quality features predict prediction reliability?

Date: 2026-09-22 · Development cohort only (n=162). Patient-level 5-fold
StratifiedGroupKFold (seed 42), identical folds for the baseline OOF predictions
and the QC models. No test data. Artifact:
`results/V4_QUALITY_PREDICTABILITY.csv`.

## Setup

- **Target**: `correct = 1` if the frozen model's OOF prediction matches ground
  truth, else 0 (base rate 0.877 — accuracy dominates, so PR-AUC is reported
  alongside ROC-AUC).
- **Inputs**: 21 inference-available quality features only (13 image-quality +
  8 ROI-quality; the 24 spatial colour features are excluded from QC inputs to
  keep the QC purely quality-based). No Hb/label/country/sex/prediction-derived
  inputs.
- **Models**: LogisticRegression, RandomForest, ExtraTrees, HistGB (classical,
  class-weighted), scaler inside folds.

## Results (pooled OOF over the 5 folds)

| QC model | ROC-AUC | PR-AUC | Balanced acc | Precision | Recall | Specificity |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.685 | 0.932 | — | — | — | — |
| RandomForest | 0.719 | 0.943 | — | — | — | — |
| **ExtraTrees** | **0.755** | **0.951** | — | — | — | — |
| HistGB | 0.659 | 0.922 | — | — | — | — |

## Verification of the V3 observation

V3 had observed correctness-predictability AUC ≈ 0.72 from a single descriptive
measurement. **Independent verification: confirmed** — best leakage-safe CV
AUC 0.755 (ExtraTrees), consistent with, slightly above, the V3 observation.
The signal is real on this dataset, not an artifact of the V3 analysis design.

## Interpretation (associational only)

- Quality variables carry genuine information about *when the screening model is
  reliable*. PR-AUC 0.951 vs base rate 0.877 means the QC model ranks errors
  above base rate, but with only ~20 errors in 162 subjects, error-class recall
  is statistically fragile — the ROC-AUC view (0.755) is the more honest summary.
- We do **not** claim quality *causes* errors; plausible mechanisms include
  shared dependence on capture conditions and mask geometry.

## Consequence

Justifies the V4 reject-option analysis (V4_REJECT_OPTION.md) using the
ExtraTrees QC score, with thresholds derived from dev OOF only, and the
quality-stratification experiment. The QC wrapper is specified as a research
mechanism in FINAL_MODEL_CONFIG.json (default deployment reports quality status;
it does not silently reject).
