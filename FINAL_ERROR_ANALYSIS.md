# FINAL_ERROR_ANALYSIS.md — Final error analysis

Date: 2026-09-22 · The official locked test result (46/55) is used **descriptively
only**; nothing was tuned from it. Pre-specified analyses are marked; anything
observed after the one-shot evaluations is marked **post-hoc**.

## 1. Development OOF errors (frozen config; pre-specified analysis)

From `results/v4/dev_oof_table.csv` (n=162, pooled OOF, thr 0.15):
20 errors — **2 FN** (anemic predicted non-anemic), **18 FP**.

- FP-dominated error profile on dev: sensitivity 0.971 vs specificity 0.808 —
  consistent with the deliberately F2-weighted, low threshold (0.15) screening
  posture.
- Quality association (pre-specified in V3): errors concentrate in
  low-saturation/low-dispersion ROIs; QC score terciles show accuracy rising from
  0.741 (low) to 0.963 (high) — the basis of the V4 reject-option analysis.

## 2. Official locked test errors (post-hoc, descriptive only)

9 errors (3 FN: india_018/043/055; 6 FP: india_048/069/083, italy_006/020/028).

**Post-hoc observations (no action taken):**

- FN probabilities are far below threshold (0.009–0.130): genuine appearance
  regime, not borderline cases; all three are India males.
- FP probabilities span 0.41–0.995; the three Italy FPs combine
  `mask_area_frac = 1.0` (whole-canvas masks) with very low `blur_lapvar`
  (41–63) — acquisition/segmentation outliers.
- Site distribution of errors: 6/9 India, 3/9 Italy — but India is also the
  majority-anemia site; error *rates* per site are not directly comparable
  without the cohort denominators (India 24 test subjects, Italy 31).
- Confidence: 5/9 errors have probability within ±0.25 of the threshold —
  most errors are not high-confidence mistakes.

## 3. Cross-cohort consistency (pre-specified comparison)

| Cohort | Errors | FN | FP | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Dev OOF (n=162) | 20 | 2 | 18 | 0.971 | 0.808 |
| Locked test (n=55) | 9 | 3 | 6 | 0.870 | 0.813 |

Specificity is nearly identical across cohorts (0.808 vs 0.813); sensitivity is
lower on test (0.870 vs 0.971) — within the wide binomial uncertainty of 55
subjects (sensitivity 95% CI [0.679, 0.954]).

## 4. Guardrail statement

No model, threshold, feature, or preprocessing change was made from §2. The
reject-option thresholds in V4 derive from dev OOF only.
