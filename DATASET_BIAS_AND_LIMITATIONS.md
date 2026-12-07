# DATASET_BIAS_AND_LIMITATIONS.md — Dataset bias analysis and limitations

Date: 2026-09-22 · Evidence-based discussion using only project data. Language:
"potential source of bias" / "possible confounding" / "limitation".

## 1. Sample size

217 usable subjects (162 dev / 55 test) is small for a screening study. Consequences
observed in this project: wide Wilson CIs on the locked test (accuracy
[71.7%, 91.1%]; sensitivity [67.9%, 95.4%]); fold-level metric volatility
(V4 fold F2 0.89–0.97); and the V4 conclusion that site-held-out estimates are
directionally informative only.

## 2. India/Italy imbalance and prevalence imbalance

Dev cohort: India 71 (51 anemic, 72% prevalence) vs Italy 91 (17 anemic, 19%).
This is a **possible confounding** source: a model can partially separate sites
by appearance (V4: quality features differ by country, 38/45 p<0.05; brightness
Cohen's |d| up to 1.6). Because the frozen split is country×label stratified, both
cohorts mix sites — but any feature that co-varies with site may act as an
implicit site proxy. The V4 site-held-out collapse (India→Italy F2 0.625,
Italy→India F2 0.096 vs within-site references 0.955/0.843) is direct evidence
that **site shift, not subject sampling alone, drives a large performance
component**.

## 3. Acquisition / site differences

Italy images are brighter (mean luma 136.8 vs 98.8), more clipped (24% have
≥254-saturated pixels vs 0% India), and use different mask/segmentation style
(6 Italy subjects have `mask_area_frac = 1.0`). These are **potential sources of
bias** for any color-based feature and plausibly explain part of the site-transfer
failure; they also motivate the QC/reject-option research direction.

## 4. Missing-Hb subject

italy_093 excluded (no Hb; dataset-flagged ELIMINATO). Limitation: negligible
numerically (1/218), but exclusion criteria were dataset-driven, not chosen.

## 5. Demographic imbalance

Sex is recorded but age is only partially usable; label thresholds are
sex-specific (WHO), which is handled correctly in labeling. **Potential
limitation**: if sex or age correlates with capture conditions within a site,
color features could encode demographic structure; this cannot be excluded with
the available metadata and was not explicitly tested (sex was never a feature).

## 6. ROI/mask differences

Masks are manual segmentations (by the dataset authors). Style varies (crescent
slants, 6 whole-canvas masks). V2's eroded/central mask variants and V3's mask
geometry features partially probe this, but **segmentation quality itself was not
independently validated**; mask-style differences are a possible confounder that
co-varies with site.

## 7. Image-quality variation

Quality varies widely (brightness 50–252; dynamic range 0–147; QC tercile
accuracy 0.741→0.963). The V3/V4 finding that quality features do not improve
screening **but do predict error** suggests quality is a reliability factor, not
a predictive one — a limitation of the acquisition, not of the label.

## 8. Lack of external validation

No independent external anemia/eye-image dataset was available in the project
(see `EXTERNAL_VALIDATION.md`). All evidence is internal to EYES-DEFY. This is
the single largest limitation for any generalization claim.

## 9. Test-set size and reuse

The 55-subject test set has now supported two one-shot evaluations (V2 and V3 —
the latter on an identical configuration, so no additional selection pressure)
and is otherwise untouched in V4. It remains small; even the official 83.64%
accuracy has a ±9-point CI. The test set is **reporting-only** going forward.

## 10. Metric uncertainty

All reported CV numbers are pooled-OOF point estimates with fold std; folds are
not independent subjects, so no test-based significance is claimed across folds.
Wilson CIs are provided for all test proportions; none of the headline V2/V3/V4
differences were tested for statistical significance (insufficient power), and
none are claimed.
