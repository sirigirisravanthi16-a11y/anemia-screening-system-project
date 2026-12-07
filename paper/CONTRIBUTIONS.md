# CONTRIBUTIONS.md — Evidence-supported contributions only

**Contribution 1 — Dataset/pipeline engineering.**
A deterministic, resumable, end-to-end pipeline (metadata → features → CV →
freeze → one-shot test → audits) over EYES-DEFY-ANEMIA, with pixel-verified ROI
handling, duplicate auditing (0 exact / 0 perceptual pairs), frozen patient-level
splits, and automated leakage/security/reproducibility checks (17/17 leakage
items PASS; 12/12 test-suite items PASS). *Evidence*: src/ pipeline,
FINAL_TEST_REPORT.md, FINAL_LEAKAGE_AUDIT.md.

**Contribution 2 — Handcrafted feature engineering.**
A 324-feature V2 block (per-channel percentile statistics across RGB/nRGB/HSV/
Lab, chromatic ratios, circular hue stats, GLCM, LBP, grid/spatial statistics)
plus a documented 45-feature quality/spatial block (13 image-quality, 8
ROI-quality, 24 spatial-colour), each with a dictionary entry covering
definition, inference-availability, and leakage risk. *Evidence*:
FEATURE_DICTIONARY.md, V3_FEATURE_DICTIONARY.md.

**Contribution 3 — Leakage-safe patient-level evaluation.**
Frozen country×label-stratified patient-level split; selectors/scalers inside
folds; thresholds from development OOF only; test set used exactly once (V2),
once more only because V3 selected the identical configuration, and never in V4.
*Evidence*: FINAL_LEAKAGE_AUDIT.md (17 PASS), reproducibility PASS artifacts.

**Contribution 4 — Controlled V2/V3/V4 ablations.**
V2: 13,590-config staged search with checkpointing. V3: 288-config feature-group
ablation under a pre-declared selection rule. V4: 6-variant robustness ablation
of preprocessing/ROI/feature-group perturbations. Includes documented negative
results (quality/spatial features do not beat the colour baseline; no ≥90%
accuracy). *Evidence*: results/V3_ABLATION_RESULTS.csv,
results/V4_ROBUSTNESS_ABLATION.csv, V3_MODEL_SELECTION.md, V4_MODEL_DECISION.md.

**Contribution 5 — Quality/acquisition robustness analysis.**
First systematic site-held-out analysis on this dataset (to the extent of our
literature search): transfer F2 0.625 (India→Italy) / 0.096 (Italy→India) vs
within-site 0.955/0.843; leakage-safe verification of correctness-predictability
from quality features (ROC-AUC 0.755); reject-option retention curve (accuracy
among retained 87.7% → 92.3% at 79.6% coverage) and QC tercile stratification
(0.741/0.926/0.963). *Evidence*: results/V4_SITE_ROBUSTNESS.csv,
V4_QUALITY_PREDICTABILITY.csv, V4_REJECT_OPTION_RESULTS.csv,
results/v4/quality_strata.csv.

**Explicitly not claimed**: clinical validity; diagnostic performance; a new
biomarker; algorithmic novelty; "first ever" status for any of the above.
