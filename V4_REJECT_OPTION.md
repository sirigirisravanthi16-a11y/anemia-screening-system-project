# V4_REJECT_OPTION.md — Quality-control reject-option analysis (development OOF only)

Date: 2026-09-22 · Data: dev cohort OOF predictions of the frozen configuration +
ExtraTrees QC score (correctness probability, dev-CV AUC 0.755). Thresholds
derived from development OOF only. The locked test set was **not** used.
Artifact: `results/V4_REJECT_OPTION_RESULTS.csv`.

## Framing (mandatory per brief)

Every accuracy figure below is **"accuracy among retained images at X% coverage"**.
Rejection is *not* an improvement in overall diagnostic accuracy: the model still
misclassifies exactly the same subjects; the QC mechanism only identifies cases
where the prediction should not be trusted and a recapture should be requested.

## Results (pooled dev OOF, n=162)

| Retention | Coverage | Rejected | Accuracy (retained) | Sensitivity (retained) | Specificity (retained) | F2 (retained) |
|---|---|---|---|---|---|---|
| 100% | 1.000 | 0 | 0.877 | 0.971 | 0.809 | 0.927 |
| 95% | 0.944 | 9 | 0.895 | 0.968 | 0.844 | 0.933 |
| 90% | 0.895 | 17 | 0.903 | 0.967 | 0.859 | 0.936 |
| 85% | 0.846 | 25 | 0.912 | 0.963 | 0.880 | 0.935 |
| 80% | 0.796 | 33 | 0.923 | 0.960 | 0.899 | 0.937 |

## Reading

1. **Monotone improvement among retained cases**: accuracy 0.877 → 0.923 and
   specificity 0.809 → 0.899 as coverage drops to 79.6%; sensitivity stays
   ≥0.96 throughout — the QC score predominantly rejects *false-positive-prone*
   cases, which is the safer direction for a screening workflow (errors it removes
   are mostly unnecessary referrals, not missed anemia).
2. **Magnitudes are modest and CI-wide**: with only 20 OOF errors, each retention
   step moves a handful of subjects; differences of ±2–4 accuracy points are
   within binomial noise. We report the trend, not a validated operating point.
3. **Threshold provenance**: QC cut-points are dev-OOF quantiles of the QC score;
   they were never tuned on test data and the test set was never scored by the QC
   model.

## Deployment specification (research)

FINAL_MODEL_CONFIG.json records the QC wrapper: at inference, compute the QC
score; default behaviour = **report quality status** (low/medium/high tercile)
alongside the prediction; a "low" status means
**"INSUFFICIENT IMAGE QUALITY — RECAPTURE REQUIRED"** is recommended for
research workflows. Automatic silent rejection is NOT enabled — the decision to
recapture belongs to the study protocol, not the model.

## Limitations

- Correctness labels are model-relative (an error of *this* model), so the QC
  model inherits the baseline's blind spots.
- n=162 with ~20 errors: the QC model is trained on very few positives-of-
  interest; external validation of the reject mechanism is required before any
  operational claim.
- QC features partially co-vary with site (V3 country analysis) — the mechanism
  may partly act as a site-adaptive guard rather than pure quality control.
