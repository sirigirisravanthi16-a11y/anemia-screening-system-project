# FINAL_FEATURE_IMPORTANCE.md — Interpretability of the final classical ML model

Date: 2026-09-22 · Model: HistGradientBoosting on 324 handcrafted features
(palpebral/full/clahe23, threshold 0.15). All interpretability outputs use
**development data only** (permutation importance over the 5 CV validation
folds, n_repeats=5, scoring = F2 at the frozen threshold). Nothing was retuned
from these results. Artifact: `results/final_feature_importance.csv`,
`results/paper/figures/feature_importance.png`.

## Top features (mean F2 drop when permuted)

| Rank | Feature | F2 drop | Block |
|---|---|---|---|
| 1 | `hsv_high_hue_ratio` | 0.105 | derived HSV (vascular redness proxy) |
| 2 | `hsv_h_std` | 0.098 | HSV hue dispersion |
| 3 | `hsv_h_mean` | 0.086 | HSV hue level |
| 4 | `lab_a_mean` | 0.079 | Lab a* (redness axis) |
| 5 | `hsv_h_p75` | 0.072 | hue upper quantile |
| 6 | `rgb_r_p90` | 0.062 | red-channel upper quantile |
| 7 | `nrgb_b_p90` | 0.058 | normalized blue quantile |
| 8 | `lab_b_p10` | 0.052 | Lab b* lower quantile |
| 9 | `grid3x3_sat_r1c2` | 0.096 | spatial saturation (mid-right cell) |
| 10 | `rgb_g_std` | 0.025 | green dispersion |

## Reading

1. **Hue statistics dominate** (`hsv_high_hue_ratio`, `hsv_h_std/mean/p75`): the
   red-vs-non-red balance of the palpebral tissue is the strongest signal —
   consistent with the conjunctival-pallor literature and with the ESAM reference
   methodology's "High Hue Ratio".
2. **Lab a*/b\* and red-channel quantiles** follow: pallor lowers redness
   (a*) and yellowness (b*) components.
3. **Spatial structure matters** (`grid3x3_sat_*`, center-edge contrasts): local
   saturation distribution adds information beyond global means.
4. Feature groups represented in the top-20: HSV (7), Lab (5), RGB/nRGB (5),
   spatial grid (2), LBP (1) — the signal is distributed, not single-feature.

## Limitations of interpretation

- Permutation importance reflects *predictive contribution under this model and
  cohort*, not biological causation; correlated color features share importance,
  so individual values understate any single feature's joint role.
- OpenCV Lab/HSV scales are 0–255 (not perceptual units); directions ("more
  anemic → lower hue dispersion") are cohort-specific observations.
- No causal or mechanistic claim is made about anemia physiology.
