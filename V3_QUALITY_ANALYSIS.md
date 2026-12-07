# V3_QUALITY_ANALYSIS.md — Quality/spatial feature descriptive analysis (DEVELOPMENT only)

Date: 2026-09-22 · Cohort: 162 development subjects (68 anemic / 94 non-anemic).
The locked test set was not used. All statements are associational, not causal.

Artifacts: `results/v3/quality_analysis/` —
`label_associations.csv`, `error_prediction_associations.csv`,
`country_differences.csv`, `label_associations_top8.png`,
`country_distributions.png`.

## 1. Association with the anemia label (dev only)

Top |point-biserial r| features (Mann-Whitney p):

| Feature | r | p | mean anemic | mean non-anemic |
|---|---|---|---|---|
| qs_q4_rgb_std (bottom-right quadrant RGB std) | −0.691 | <1e-5 | 36.4 | 53.1 |
| qs_q4_lab_b_mean (quadrant Lab b*) | −0.669 | <1e-5 | 125.6 | 138.7 |
| qs_q2_lab_b_mean | −0.648 | <1e-5 | 123.8 | 137.9 |
| qs_q3_lab_b_mean | −0.585 | <1e-5 | 127.9 | 136.8 |
| qs_q3_rgb_std | −0.551 | <1e-5 | 41.0 | 49.3 |
| qs_q2_sat_mean | −0.543 | <1e-5 | 83.0 | 150.7 |
| q_brightness_std / q_contrast_rms | −0.472 | <1e-5 | 26.6 | 33.4 |

Interpretation (associational): anemic subjects' palpebral ROIs show **lower local
color dispersion and lower saturation** — consistent with the pallor phenotype —
and lower per-quadrant yellowness (Lab b*). The strongest spatial signal is in the
**lower/nasal quadrant**, plausibly where vessel density differs most. These are
the same directions the classical color features already exploit, which partly
explains why adding them did not improve CV: **the information is largely
redundant with G0**.

## 2. Correct vs incorrectly classified (baseline OOF, dev only)

Using the V2-equivalent baseline's OOF predictions (accuracy reproduced exactly,
0.8765): **35 of 45** V3 features differ significantly (p<0.05) between correctly
and incorrectly classified subjects. The largest separators:

| Feature | mean correct | mean incorrect | AUC (predicting correctness) |
|---|---|---|---|
| qs_q2_rgb_std | 37.7 | 25.6 | 0.726 |
| qs_q3_lab_b_mean | 133.7 | 128.3 | 0.720 |
| qs_q2_sat_mean | 128.1 | 80.9 | 0.717 |
| q_saturation_mean | 131.7 | 93.4 | 0.716 |
| q_brightness_p05 | 69.7 | 114.2 | 0.298 |

Errors are **associated with** darker, less saturated, low-dispersion ROIs — i.e.
acquisition/appearance regimes where the model is least reliable. A
correctness-classifier AUC of ~0.72 suggests quality variables carry *some*
error-predicting signal, but building a rejection rule from this would require a
separately validated experiment (none was performed; no thresholds were shipped
from this observation).

## 3. Positive vs negative predictions (dev OOF)

Predicted-positive subjects have markedly lower `q_saturation_mean` (≈83 vs 150)
and `qs_q2_rgb_std` — the model's positive calls co-occur with pale/flat-color
profiles, as expected from the pallor signal.

## 4. Country subgroup diagnostics (site confounding investigation ONLY)

38 of 45 features differ significantly between India and Italy; the largest
Cohen's |d|: `qs_q2_lab_b_mean` (d=1.56), `qs_q4_lab_b_mean` (1.48),
`q_clipped_hi_frac` (Italy mean 0.24 vs India 0.00), `q_brightness_mean`
(98.8 vs 136.8). Italy images are **brighter, more clipped, higher Lab b***.

- This is a **dataset/site confounding investigation**, not a causal claim: capture
  device, lighting, and segmentation style differ by site, and the label
  prevalence also differs by site (India 68/95 anemic vs Italy 23/122).
- Country is **not** a predictive feature anywhere in V3. Because the frozen split
  is country×label stratified, both CV folds and the test set contain both sites;
  site-correlated quality variables can therefore act as implicit site proxies —
  a limitation for external generalization, documented in V3_FINAL_REPORT.md.
- No threshold, feature, or model choice in V3 was derived from this subsection.

## 5. Consequence for the ablation

The univariate signal is real but redundant with the existing color features and
confounded with site. This pre-analysis is consistent with the ablation outcome:
no feature group beat the baseline on pooled dev-OOF F2 (see V3_MODEL_SELECTION.md).
