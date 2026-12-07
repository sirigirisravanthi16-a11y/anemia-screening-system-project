# Machine-Learning Anemia Screening from Conjunctival Photographs: A Leakage-Safe Classical Pipeline with Acquisition-Robustness and Quality-Control Analysis

*Paper-ready manuscript draft. All numbers are actual project outputs; no
statistical significance is claimed where not tested; research screening only.*

## Abstract

**Background**: Anemia affects a quarter of the world's population; conjunctival
pallor is a long-established visual sign. We evaluated whether a classical
machine-learning pipeline using handcrafted colour/texture/spatial features can
screen for anemia from smartphone-era eye photographs under a rigorously
leakage-safe, patient-level protocol, and how robust it is to acquisition/site
variation.

**Methods**: On EYES-DEFY-ANEMIA (217 usable subjects; laboratory Hb ground truth
with WHO sex-specific thresholds), we frozen a patient-level 75/25 split
(162 development / 55 test), ran a 13,590-configuration staged search (V2), a
288-configuration quality/spatial-feature ablation (V3), and an
acquisition-robustness program (V4: site-held-out transfer, quality
predictability, reject-option, and controlled perturbations) using development
data only. The decision threshold was selected on development out-of-fold
predictions; the test set was evaluated once and is reporting-only thereafter.

**Results**: The selected model — HistGradientBoosting on 324 handcrafted
features of the palpebral ROI (CLAHE) at threshold 0.15 — reached development
OOF F2 = 0.927 and, on the untouched test set (n = 55), accuracy 83.64% (46/55;
95% Wilson CI 71.7–91.1%), sensitivity 86.96%, specificity 81.25%, F2 84.75%,
and ROC-AUC 92.26% (TP 20, TN 26, FP 6, FN 3). Adding 45 image-quality,
ROI-quality, and spatial-colour features did **not** improve development OOF F2
(0.923 vs 0.927; negative result). Site-held-out transfer collapsed
(India→Italy F2 0.625; Italy→India F2 0.096), identifying site shift as the
dominant generalization risk. An ExtraTrees quality model predicted per-subject
prediction correctness at ROC-AUC 0.755; among retained cases, accuracy rose
from 87.7% (100% coverage) to 92.3% (79.6% coverage) in development OOF
analysis. **Conclusions**: handcrafted classical ML achieves useful research-grade
screening on this dataset, but site variation — not feature scarcity — is the
binding constraint; quality-based reject options are a promising, unverified
beyond-development direction. ≥90% test accuracy was not achieved.

**Keywords**: anemia; conjunctival pallor; machine learning; handcrafted
features; leakage-safe evaluation; reject option; dataset shift.

## 1. Introduction

Non-invasive anemia screening from eye images is attractive where phlebotomy is
costly. Published work on the EYES-DEFY-ANEMIA dataset includes colour-feature
classical models and recent deep-learning approaches. Two weaknesses recur in
the literature: subject-level leakage (augmentations split across train/test)
and optimistic single-split reporting. We designed this study to answer a
narrower question honestly: *what does a strictly leakage-safe classical
pipeline actually achieve on this dataset, and what limits it?*

## 2. Related Work

Dimauro et al. introduced EYES-DEFY-ANEMIA with a colour-feature classical
approach (F2 ≈ 86.4%). Ramos-Soto et al. applied WHO sex-specific thresholds and
deep models (with augmentation before splitting). ESAM provides a reference
feature methodology (CLAHE, High-Hue-Ratio, entropy). Deep-learning studies
(Esfahani; Sehar) use the same images with neural networks — out of our
classical-only scope. Reject-option and dataset-shift methodologies are standard
in medical-ML literature; we apply them rather than propose new theory.
(Full source table: `literature/final_references.csv`.)

## 3. Materials and Methods

### 3.1 Dataset
218 subjects (India 95, Italy 123); one photograph each; manually segmented
palpebral/forniceal/combined ROI PNGs whose alpha channel is the mask. Italy #93
excluded (no Hb) → 217 usable. Raw data is license-restricted (IEEE DataPort)
and never redistributed.

### 3.2 Ground truth
Anemia = Hb < 12 g/dL (female) / < 13 g/dL (male) (WHO, non-pregnant). Hb is
never a feature.

### 3.3 Image processing
ROI PNG → RGB + mask (`alpha>0 & any(rgb>0)`); mask variants (full/eroded/
central); preprocessing variants (raw, CLAHE 1.8/2.3, gray-world, illumination
normalization, bilateral denoise).

### 3.4 Handcrafted feature engineering
324 V2 features: RGB/normalized-RGB/HSV/Lab per-channel percentile blocks,
chromatic ratios, circular hue statistics, gray entropy, Laplacian blur,
center-edge contrasts, 3×3 grid statistics, 32-level GLCM (gray + Lab-L),
LBP(8,1) histograms, mask geometry. V3 added 45 quality/spatial features
(13 + 8 + 24; documented in V3_FEATURE_DICTIONARY.md).

### 3.5 Classical ML
LogisticRegression, Linear/RBF SVM, RandomForest, ExtraTrees, HistGB, XGBoost,
KNN, GaussianNB, QDA, DecisionTree (sklearn/xgboost only).

### 3.6 Leakage-safe evaluation
Frozen patient-level 75/25 split (seed 42, country×label-stratified); 5-fold
StratifiedGroupKFold (seed 42) on development; scaler/selector inside folds;
F2-optimal threshold on pooled dev OOF (0.05–0.95 grid); one-shot test use.
Automated leakage/security/reproducibility audits (all PASS).

## 4. Experimental design (versions)

- **V1**: 92-feature baseline sweep (logistic regression selected).
- **V2**: staged search (screen → viewpoint grid → SMOTE → thresholds →
  ensembles; 13,590 configs) → HistGB winner.
- **V3**: 288-config ablation of 45 quality/spatial features under a
  pre-declared selection rule.
- **V4**: site-held-out transfer, QC correctness modelling, reject-option
  retention curve, quality strata, 6-variant robustness ablation.

## 5. Results

### 5.1 Official locked test result (n=55; one-shot, frozen config)

| Metric | Value | 95% Wilson CI |
|---|---|---|
| Accuracy | **83.64% (46/55)** | [71.7, 91.1] |
| Sensitivity | 86.96% | [67.9, 95.5] |
| Specificity | 81.25% | [64.7, 91.1] |
| F1 | 81.63% | — |
| F2 | 84.75% | — |
| ROC-AUC | 92.26% | — |

Confusion matrix: TP 20, TN 26, FP 6, FN 3. (ROC-AUC 92.26% is a ranking
metric, **not** accuracy.)

### 5.2 Ablations

V2 stage contributions and the V3 group ablation are tabulated in
`results/paper/tables/table_ablation.csv` and `results/V3_ABLATION_RESULTS.csv`.
Headline: no quality/spatial group improved pooled dev-OOF F2 (0.923 vs 0.927).

### 5.3 Acquisition robustness

Site-held-out: India→Italy F2 0.625 (sens 0.941, spec 0.405, AUC 0.886);
Italy→India F2 0.096 (AUC 0.582); within-site references 0.955/0.843. The frozen
threshold does not transfer; discrimination survives one direction only.

### 5.4 Quality control

Correctness-predictability: best dev-CV ROC-AUC 0.755 (ExtraTrees; PR-AUC 0.951,
base rate 0.877). Retention curve (dev OOF): accuracy 87.7% → 92.3% as coverage
falls 100% → 79.6%; sensitivity never below 0.96. QC terciles: accuracy 0.741 /
0.926 / 0.963.

### 5.5 Interpretability

Permutation importance (dev folds): HSV hue statistics dominate
(`hsv_high_hue_ratio`, `hsv_h_std/mean/p75`), followed by Lab a*/b* and red-channel
quantiles; spatial grid saturation features contribute. Predictive, not causal.

## 6. Discussion

The binding constraint on this dataset is **acquisition/site shift**, not feature
quantity: colour statistics co-vary with capture conditions (Italy brighter,
more clipped; different mask style), and cross-site decision thresholds fail
even when ranking partially survives. Quality variables are more useful for
*reliability estimation* than for *prediction*: they did not improve F2 but do
identify when the model should not be trusted. Compared with V1 (logistic
regression, recall 1.000, specificity 0.625), the selected model trades missed
cases for far fewer false alarms — a posture choice that must be made
explicitly by screening programs, not implicitly by threshold search.

## 7. Limitations

Small single-dataset cohort; 55-subject test set with ±9 pp CI on accuracy;
site/prevalence imbalance; manual masks of unvalidated quality; QC partially
site-confounded; no external validation; test set now reporting-only. Full
list: DATASET_BIAS_AND_LIMITATIONS.md.

## 8. Conclusions

A rigorously evaluated classical pipeline achieves 83.64% test accuracy
(92.26% ROC-AUC) for research screening of anemia from conjunctival photographs,
with honest negative results on quality-feature augmentation and site
transferability. Quality-aware reject options and site-normalized validation on
external data are the highest-value next steps.

## 9. Web demonstration

A web-based inference demonstration of the frozen model is included
(FastAPI backend + static frontend, `docs/WEB_INFERENCE.md`). The website
executes the identical frozen pipeline (user-confirmed conjunctival crop →
training-order preprocessing/features → frozen HistGB → threshold 0.15) and
reports the research screening result with quality context and disclaimers.
The website is **not** a new validation dataset: website-user results were not
collected and are not included in this paper. Inclusion of prospective
user-collected cases would require a separately approved study protocol.

## 10. Data and code availability

Pipeline code is in `src/` and `scripts/` (reproduction:
REPRODUCTION_GUIDE.md). The dataset must be obtained from IEEE DataPort
(DATA_LICENSE_NOTES.md); raw images are not redistributed.

## References

See `literature/final_references.csv` (R1–R10). No fabricated references.
