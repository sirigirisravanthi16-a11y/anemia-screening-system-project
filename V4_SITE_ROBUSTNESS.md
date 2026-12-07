# V4_SITE_ROBUSTNESS.md — Site/country robustness (development cohort only)

Date: 2026-09-22 · Data: 162 dev subjects (India 71: 51 anemic; Italy 91: 17 anemic).
The locked test set was **not** used. Country is a grouping variable only — never
a feature. Frozen configuration (HistGB/palpebral/full/clahe23/thr 0.15) trained
per direction; no re-tuning. Artifact: `results/V4_SITE_ROBUSTNESS.csv`.

## Sample-size caveat (stated first)

The eval-side minority class is small (Italy: 17 anemic; India: 20 non-anemic).
Wilson CIs on these proportions are ±15–20 points. These experiments are
**directional evidence**, not precise estimates.

## Results

| Experiment | n_eval | Accuracy | Balanced acc | Sensitivity | Specificity | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Train India → eval Italy | 91 | 0.506 | 0.673 | 0.941 | 0.405 | 0.416 | 0.625 | 0.886 |
| Train Italy → eval India | 71 | 0.338 | 0.539 | 0.078 | 1.000 | 0.146 | 0.096 | 0.582 |
| Within-India (OOF ref) | 71 | 0.831 | 0.700 | 1.000 | 0.400 | 0.895 | 0.955 | 0.685 |
| Within-Italy (OOF ref) | 91 | 0.912 | 0.901 | 0.882 | 0.919 | 0.789 | 0.843 | 0.900 |

## Findings

1. **Site transfer degrades severely in both directions.** India→Italy retains
   high sensitivity (0.941) with poor specificity (0.405) — the model over-flags
   anemia on Italian images. Italy→India collapses (F2 0.096): trained on
   19%-prevalence data, the frozen 0.15 threshold misses most Indian anemic
   subjects at that operating point.
2. **Discrimination vs calibration must be separated.** India→Italy ROC-AUC
   (0.886) remains respectable while F2 collapses — ranking survives site shift
   better than the fixed-threshold decision. Italy→India AUC (0.582) is near
   chance: ranking itself fails in that direction.
3. **Mechanism (consistent with V3 quality analysis):** Italian captures are
   brighter/more clipped with different mask style; Indian captures darker with
   72% anemia prevalence. Colour statistics co-vary with site; a site-mixed
   model therefore learns partly site-specific decision rules.
4. **Consequence for the final model:** the frozen single-site-mixed model is
   **not** site-robust; site generalization requires either site normalization
   (future work) or per-site calibration data. This is recorded as decision
   evidence in V4_MODEL_DECISION.md (category A evidence) and as a headline
   limitation in the final report.

## Honest interpretation limits

- Small eval minorities → wide CIs; the Italy→India F2 collapse is qualitatively
  robust (sensitivity 0.078 with n=51 anemic) but its exact value is imprecise.
- These experiments inform the model decision and limitations; they were **not**
  used to select features, thresholds, or preprocessing (no re-tuning occurred).
