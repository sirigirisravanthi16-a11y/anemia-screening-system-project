# FINAL_REPORT.md — Classical ML anemia screening from EYES-DEFY conjunctival images

Generated 2026-09-21 · All numbers below are **actual outputs** of the runs in `results/`
(seed 42; nothing is hard-coded or estimated).

## 1. Abstract

We built an ML-only (no deep learning) pipeline for non-invasive anemia screening from the
EYES-DEFY-ANEMIA dataset (218 subjects, India + Italy) using the dataset's provided manual
conjunctival segmentations, handcrafted colour/statistical features (RGB/HSV/Lab statistics,
chromatic ratios, gray entropy/brightness, spatial summary), and classical classifiers.
With a patient-level stratified holdout and 5-fold group cross-validation, the CV-selected
configuration (logistic regression on 20 MI-selected features from the palpebral ROI with
CLAHE) reached **CV F2 = 0.932 ± 0.030** and, evaluated once on the untouched test set
(n = 55), **test F2 = 0.906** at the train-derived screening threshold, with **recall 1.000,
precision 0.657, specificity 0.625, accuracy 0.782 (95% CI 0.652–0.878), ROC-AUC 0.893**.
The high F2 with moderate accuracy reflects the F2-optimised screening threshold: the model
misses no anemic subject at the cost of false-positive flags. A seed-sensitivity analysis
(5 holdout seeds) gave F2 = 0.888 ± 0.047. Secondary Hb regression (random forest on the
combined ROI) reached test MAE 1.40 g/dL (RMSE 1.91, R² 0.41) versus a 2.07 g/dL median
baseline. Results are consistent with, but not directly comparable to, the published
F2 ≈ 86.4% colour-feature baseline of the dataset authors; the small sample demands
caution against overclaiming generalisation.

## 2. Research question

Can laboratory-Hb-validated anemia status be screened non-invasively from conjunctival eye
images using classical image processing + handcrafted features + classical ML, with a
leakage-safe evaluation protocol — and what performance is honestly attainable?

## 3. Dataset

EYES-DEFY-ANEMIA (IEEE DataPort, DOI 10.21227/t5s2-4j73): 218 subjects (95 India,
123 Italy), one original smartphone eye photograph each, plus manually segmented
palpebral / forniceal / combined (palpebral+forniceal) ROI PNGs whose **alpha channel is
the manual mask** and whose RGB channels carry the image content. Metadata: `India.xlsx`
(95 rows) and `Italy.xlsx` (123 rows) with `Number, Hgb, Gender, Age, Note`.

## 4. Dataset audit

Full details: `AUDIT_REPORT.md`, `DATASET_AUDIT.md`, `results/DATASET_AUDIT.csv`.

| Item | Value |
|---|---|
| Total files / images | 865 / 862 (218 jpg + 644 png) |
| Subjects | 218 (India 95, Italy 123) |
| Missing Hb | 1 (Italy #93 → excluded; 217 usable) |
| Anemic / non-anemic | 91 / 126 (India 68/27; Italy 23/103) |
| Duplicates / unreadable / unmatched | 2 / 0 / 0 |
| Missing ROI | palpebral 0 (1 typo recovered); forniceal & combined 6 (Italy 1,35,54,58,75,109) |
| Italian comma-decimal Hb parsed | 15 |

## 5. Ground truth

Laboratory Hb (g/dL) from the xlsx files; anemia = **Hb < 12 (female) / < 13 (male) g/dL**
(WHO, non-pregnant). Full rationale: `LABEL_DEFINITION.md`. Italy #93 excluded
(no Hb). Hb values themselves are never used as features.

## 6. Preprocessing

- ROI loading from RGBA PNGs (16-bit variants normalised); mask = opaque non-black region.
- Two variants compared by CV only: `raw` and `clahe` (CLAHE on Lab L, clip 2.0, 8×8).
- No resizing; statistics are resolution-independent. Scaler/imputation fitted inside
  training folds only. The CV winner used **CLAHE**.

## 7. ROI extraction

The dataset's provided segmentations are used directly (no learned segmentation).
Strategies evaluated separately (CV-best per ROI):

| ROI | Best CV F2 | Config |
|---|---|---|
| palpebral | **0.932** | LogReg, CLAHE, H_all, k=20 |
| combined | 0.925 | RandomForest, CLAHE, B_hsv |
| forniceal | 0.923 | LogReg, CLAHE, G_rgb_hsv_lab |

Palpebral won; forniceal/combined experiments exclude the 6 Italy subjects lacking those ROIs.

## 8. Feature engineering

92 features per (ROI × variant) — see `FEATURE_DICTIONARY.md`: 9 channels (R,G,B,H,S,V,L,a,b)
× 9 statistics (mean, std, median, min, max, p10, p25, p75, p90) + R/G, R/B, G/B ratios +
R−G, R−B, G−B differences + high-hue-ratio + Lab(a−b) + gray brightness + gray entropy +
spatial center-vs-edge.

## 9. Feature selection

Mutual-information `SelectKBest` (k ∈ {all, 20, 35}) **inside every CV fold**, compared
against all features. k=20 won for the final config; selected features are dominated by
HSV-hue percentiles, RGB red percentiles and Lab-b statistics
(`results/cv_results.csv`, importance table below).

## 10. Experimental design

Experiment matrix: {palpebral, forniceal, combined} × {raw, clahe} × feature sets
A_rgb … H_all (+ experiment I = MI selection) × 7 models (SVM, RandomForest, XGBoost,
DecisionTree, KNN, LogisticRegression, NaiveBayes) × k ∈ {all,20,35} = **1008 configs**,
each with a small per-model grid, all under 5-fold StratifiedGroupKFold on the training
partition (`results/cv_results.csv`).

## 11. Models

SVM (RBF), Random Forest, XGBoost, Decision Tree, KNN, Logistic Regression, Gaussian NB —
classical only; class imbalance handled by `class_weight="balanced"` (training folds only).

## 12. Hyperparameter tuning

Small grids per model (e.g. SVM C∈{0.3,1,3,10} × γ∈{scale,0.01,0.1}; RF depth/leaf grid;
XGB {150,300}×{2,3}×{0.05,0.1}) scored by CV F2 with F2-optimised per-fold thresholds.
Locked winner: **LogisticRegression C=1** (the SVM's best CV F2 was 0.930, within noise).

## 13. Evaluation protocol

Patient-level stratified holdout (75/25, stratified country×label, seed 42) → group-CV
selection on train only → threshold 0.25 locked from training OOF predictions → **single**
test evaluation. No test-derived choice at any step. Multi-seed sensitivity documented but
never used for selection.

## 14. Results

| Metric | CV (5-fold, train) | Test (n=55, 23 anemic) |
|---|---|---|
| F2 | 0.932 ± 0.030 | **0.906** |
| F1 | 0.848 | 0.793 |
| Recall | — | 1.000 |
| Precision | — | 0.657 |
| Specificity | — | 0.625 |
| Accuracy | 0.846 | 0.782 (CI95 0.652–0.878) |
| Balanced accuracy | — | 0.813 |
| ROC-AUC | — | 0.893 |

Sensitivity across 5 holdout seeds: F2 0.888 ± 0.047, accuracy 0.804 ± 0.035
(`results/test_sensitivity_multiseed.csv`). **Can we exceed 90%?** Test F2 (the screening
metric) exceeds 0.90; accuracy does not (78.2%, CI includes 65–88%) — at n=55 a single
test image is worth ±1.8 percentage points, and the honest claim is "high-sensitivity
screening with moderate specificity".

## 15. Confusion matrix (test)

| | pred non-anemic | pred anemic |
|---|---|---|
| **actual non-anemic** | 20 | 12 |
| **actual anemic** | 0 | 23 |

Artifacts: `results/confusion_matrices/final_model.csv`, `results/plots/confusion_matrix_final.png`.

## 16. Feature importance

Permutation importance (test set, descriptive — *associated with model prediction*, not causal):
top features are `hsv_h_p10` (0.094), `rgb_r_p90` (0.073), and the Lab-b family
(`lab_b_p25/mean/median/p90/max`, 0.02–0.03) — i.e. hue saturation bounds, red-channel
upper percentiles and yellowness of the palpebral mucosa.
`results/feature_importance/final_model_perm_importance.csv`, `results/plots/feature_importance_final.png`.

## 17. Comparison with published work

| Method | Dataset | Feature type | Metric | Published | Ours | Protocol |
|---|---|---|---|---|---|---|
| EYES-DEFY authors' colour-feature pipeline | EYES-DEFY (authors' eval) | colour features from segmented conjunctiva | **F2** | 0.864 | — | PUBLISHED (Dimauro et al. 2023) |
| **Our locked model** (LogReg + MI-k20, palpebral, CLAHE) | EYES-DEFY 217 usable | handcrafted RGB/HSV/Lab + ratios/gray/spatial | F2 | — | 0.906 | OURS: patient-level holdout, group CV, single test eval |
| Our seed sensitivity (5 seeds) | same | same | F2 | — | 0.888 ± 0.047 | OURS: sensitivity analysis |
| Ramos-Soto et al. 2025 (ViT, DL — outside our scope) | EYES-DEFY | deep features | accuracy | 0.985 (aug-before-split protocol) | — | PUBLISHED; noted for context only |

Our F2 is numerically higher than the published 86.4% F2 but under a **different, stricter
protocol** (patient-level stratification, threshold from train only); the comparison is
contextual, not like-for-like.

## 18. Limitations

- Small n (217 usable; test n=55) → wide CIs; no external cohort.
- Country confounding (India/Italy acquisition and prevalence differ); stratified but not
  eliminated; no cross-country generalisation test here.
- One image per subject: patient-level leakage cannot occur, but also no within-patient
  robustness can be estimated.
- Pregnancy status unknown → WHO non-pregnant thresholds applied uniformly.
- Six Italy subjects lack forniceal/combined ROIs (excluded per experiment).
- F2-optimal threshold maximises screening sensitivity at a precision cost; operating
  point must be chosen per deployment need.

## 19. Leakage audit

All automated checks **PASS** (`results/leakage_checks.csv`): no Hb/sex/country/age
features; train/test patient-disjoint (0 overlaps); deterministic split under seed 42;
one row per patient; feature selection and thresholding inside training data only; no
SMOTE/oversampling; no deep-learning components; raw data untouched (865 files verified).

## 20. Reproducibility information

- Seed 42 everywhere; test_size 0.25; 5-fold StratifiedGroupKFold.
- Library versions: Python 3.13.2, scikit-learn 1.9.0, OpenCV 4.13.0, XGBoost 3.4.0,
  pandas 2.3.3, numpy 2.4.2 (`results/reproducibility_manifest.json`).
- Pipeline order: `src/build_metadata.py` → `src/extract_features.py` →
  `src/train_classifiers.py` → `src/final_eval.py` → `src/stability.py` →
  `src/train_regressors.py` → `src/leakage_checks.py` → `src/make_report_artifacts.py`
  → `src/dataset_audit.py`.
- All results as CSV/JSON under `results/`; final fitted model: `results/final_model.joblib`.

## 21. Conclusion

Classical ML on dataset-provided conjunctival ROIs achieves leakage-safe CV F2 ≈ 0.93 and
test F2 ≈ 0.91 with perfect test recall and moderate specificity — a credible screening
profile consistent with the published colour-feature baseline. Accuracy-style claims above
90% are **not** supported at this sample size and are not made.

## 22. Future work

- External validation cohort; cross-country leave-one-country-out evaluation.
- Calibration and cost-sensitive thresholding for deployment; per-sex performance audits.
- Resolution/illumination-robust features; test-time colour-constancy benchmarking.
- Larger, multi-centre datasets before any clinical claim.

## 25–26 note on dataset size and final run

Sample and class counts are reported throughout; Wilson CI on test accuracy is included;
CV statistics are mean ± std; the final locked model was fitted on the training partition
and evaluated on the test partition exactly once, then saved.
