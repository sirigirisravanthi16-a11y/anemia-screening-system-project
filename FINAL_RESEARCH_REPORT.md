# FINAL_RESEARCH_REPORT.md — ML anemia screening from conjunctival images (V1→V4)

Generated 2026-09-22 · Every number is an actual project output. This is a
**research screening** study; nothing here is a claim of clinical validity,
diagnosis, or deployment readiness.

---

TITLE: *Machine-Learning Anemia Screening from Conjunctival Photographs: A
Leakage-Safe Classical Pipeline with Acquisition-Robustness and Quality-Control
Analysis*

## Abstract

On EYES-DEFY-ANEMIA (217 usable subjects; WHO sex-specific Hb labels), a
leakage-safe patient-level classical-ML pipeline (HistGradientBoosting on 324
handcrafted palpebral/CLAHE features, threshold 0.15 selected on development
OOF) reached development-CV F2 = 0.927 and, on the untouched 55-subject test
set, **accuracy 83.64% (46/55; 95% CI 71.7–91.1%), sensitivity 86.96%,
specificity 81.25%, F2 84.75%, ROC-AUC 92.26%** (TP 20/TN 26/FP 6/FN 3). A
288-config ablation showed that 45 additional quality/spatial features do **not**
improve dev-CV F2 (0.923 vs 0.927 — negative result). Site-held-out transfer
collapsed (F2 0.625 / 0.096), exposing acquisition/site shift as the dominant
limitation. A quality model predicted per-subject correctness (ROC-AUC 0.755),
and a dev-only reject-option analysis raised accuracy among retained cases to
92.3% at 79.6% coverage. The ≥90% accuracy target was not achieved and was not
forced.

## 1. Introduction

Anemia screening by visual pallor assessment is old clinical practice; machine
learning on smartphone-era eye photographs promises scalable screening. Published
studies on this dataset exhibit leakage risks (augmentation before splitting) and
thin robustness analysis. We asked what a strictly leakage-safe classical
pipeline achieves, and what actually limits it.

## 2. Research question

*How robust is a classical-ML anemia screening pipeline to acquisition/site
variation and poor-quality capture, and can a pre-classification quality-control
mechanism identify images unsuitable for reliable screening?* — plus the
prerequisite question of the best leakage-safe classical configuration.

## 3. Dataset

EYES-DEFY-ANEMIA (IEEE DataPort DOI 10.21227/t5s2-4j73): 218 subjects (India 95,
Italy 123), one photograph each, manual ROI PNGs with alpha masks. Italy #93
excluded (no Hb) → 217 usable. Raw data is license-restricted and never
redistributed (DATA_LICENSE_NOTES.md).

## 4. Ground truth

Anemia = Hb < 12 g/dL (female) / < 13 g/dL (male) (WHO, non-pregnant), from
laboratory Hb. Hb itself never enters the features (automated guard + audit).

## 5. Data preparation

Metadata build (label derivation, typo-recovery of one ROI filename, Italian
comma-decimal parsing), duplicate audit (0 exact / 0 perceptual pairs dataset-
wide), integrity checks (labels consistent with Hb; ROIs decode). See
FINAL_DATA_INTEGRITY.md (PASS).

## 6. Patient-level splitting

Frozen 75/25 split (seed 42, stratified country×label): 162 dev (68 anemic) /
55 test (23 anemic); patient IDs disjoint (asserted on every load); one image
per subject with group-safe CV nevertheless enforced.

## 7. Handcrafted feature engineering

V2: 324 features — RGB/normalized-RGB/HSV/Lab percentile blocks (9 stats × 19),
chromatic ratios, circular hue moments, gray entropy, Laplacian blur variance,
center-edge contrasts, 3×3 grid statistics, GLCM (gray + Lab-L), LBP(8,1) hist,
mask geometry. V3: +45 quality/spatial features (13 image-quality, 8 ROI-quality,
24 spatial-colour) — all inference-available, all documented
(V3_FEATURE_DICTIONARY.md).

## 8. Classical ML methods

LogisticRegression, Linear/RBF SVM, RandomForest, ExtraTrees, HistGB, XGBoost,
KNN, DecisionTree, GaussianNB, QDA (sklearn/xgboost). No neural networks of any
kind.

## 9. V1 baseline

Logistic regression (20 MI features, CLAHE, thr 0.25): test accuracy 78.18%,
F2 0.9055, recall 1.000, specificity 0.625, ROC-AUC 0.8927 (recorded values;
deterministic reproduction in `results/baseline_v1/`).

## 10. V2 optimization

Staged search (screen → viewpoint grid → SMOTE-in-folds → OOF thresholds →
ensembles): 13,590 configurations, checkpointed/resumable, dev-only. Winner:
HistGB (lr 0.1, ≤15 leaves), palpebral/full/clahe23, no selector, threshold
0.15. One-shot test: accuracy 83.64% (46/55), F2 0.8475, sensitivity 0.8696,
specificity 0.8125, ROC-AUC 0.9226. Ensembles (VotingSoft 0.912, Stacking 0.900
dev-CV) lost to the single model.

## 11. V3 quality-aware ablation

288 configs (6 feature groups × 8 models × 2 param sets × 3 selectors), one
protocol; pre-declared selection rule (recall ≥0.85, specificity ≥0.70, max OOF
F2, tie→balanced acc→parsimony). **Negative result**: no augmented group beat the
baseline (best 0.9229 vs 0.9270); the baseline was re-selected; the test outcome
equals V2's by construction. Full table: results/V3_ABLATION_RESULTS.csv.

## 12. V4 acquisition robustness

- **Site transfer**: India→Italy F2 0.625 (sens 0.941, spec 0.405, AUC 0.886);
  Italy→India F2 0.096 (AUC 0.582); within-site OOF references 0.955/0.843.
  Decision thresholds do not transfer; the pipeline is not site-robust.
- **Grouped CV**: pooled OOF F2 0.9270; per-fold F2 0.890–0.972 (stable).
- **Robustness ablation**: no-CLAHE 0.889, forniceal ROI 0.845, +quality 0.919,
  +spatial 0.910, +both 0.896 — all below baseline 0.927.

## 13. Quality-control / reject option

ExtraTrees QC model predicts per-subject correctness from 21 inference-available
quality features: dev-CV ROC-AUC 0.755 (PR-AUC 0.951; base rate 0.877) —
independently verifying the V3 observation (≈0.72). Retention analysis (dev OOF):
accuracy among retained 87.7% (100% coverage) → 92.3% (79.6%); sensitivity never
below 0.96; specificity 0.809 → 0.899. QC terciles: accuracy 0.741/0.926/0.963.
Deployment spec: report quality status; recommend recapture at low QC; **no
silent automatic rejection**. All thresholds dev-derived; test untouched.

## 14. Site robustness

See §12; also V4_SITE_ROBUSTNESS.md. Country is a grouping variable only, never
a feature. Site confounding is analyzed in DATASET_BIAS_AND_LIMITATIONS.md.

## 15. Final model

Unchanged V2/V3 configuration (decision category A+B, V4_MODEL_DECISION.md):
HistGB (lr 0.1, md None, mln 15) · palpebral/full/clahe23 · 324 features ·
threshold 0.15 · seed 42 · research QC wrapper (status reporting).
Artifacts: `results/FINAL_MODEL_CONFIG.json`, `results/final_model.joblib`.

## 16. Evaluation

5-fold StratifiedGroupKFold (seed 42) on development; pooled OOF primary;
per-fold mean±std reported; Wilson CIs on all test proportions; folds not
treated as independent subjects. Fresh-process reproducibility: PASS
(FINAL_REPRODUCIBILITY.json); automated test suite 12/12 PASS
(FINAL_TEST_REPORT.md).

## 17. Results

| Version | Scope | Accuracy | Sensitivity | Specificity | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| V1 | test (recorded) | 0.7818 | 1.0000 | 0.6250 | 0.7797 | 0.9055 | 0.8927 |
| V2 | test (one-shot) | 0.8364 | 0.8696 | 0.8125 | 0.8163 | 0.8475 | 0.9226 |
| V3 | test (one-shot) | 0.8364 | 0.8696 | 0.8125 | 0.8163 | 0.8475 | 0.9226 |
| V4-final | test (official, from frozen eval) | 0.8364 | 0.8696 | 0.8125 | 0.8163 | 0.8475 | 0.9226 |
| V2/V3/V4-final | dev OOF | 0.8765 | 0.9706 | 0.8085 | 0.8684 | 0.9270 | 0.8914 |

(Full machine-readable tables: results/FINAL_RESULTS.csv,
results/paper/tables/.) ROC-AUC 92.26% is a ranking metric — accuracy is 83.64%.

## 18. Error analysis

Dev OOF: 20 errors (2 FN, 18 FP) — FP-dominant screening posture. Test: 9 errors
(3 FN india_018/043/055 with very low probabilities; 6 FP including the three
whole-canvas-mask Italy subjects). Specificity is consistent across cohorts
(0.808/0.813); sensitivity differs within wide CIs. Details:
FINAL_ERROR_ANALYSIS.md (pre-specified vs post-hoc analyses labeled).

## 19. Interpretability

Permutation importance (dev folds, F2 scoring): HSV hue statistics dominate
(`hsv_high_hue_ratio` 0.105, `hsv_h_std` 0.098, `hsv_h_mean` 0.086), then Lab
a*/b* and red-channel quantiles; spatial saturation grids contribute. Predictive
contribution, not causation. FINAL_FEATURE_IMPORTANCE.md +
results/paper/figures/feature_importance.png.

## 20. Dataset bias and limitations

Small cohort; wide CIs; India/Italy prevalence and acquisition imbalance; manual
masks of unvalidated quality; site-confounded quality variables; no external
validation; 55-subject reporting-only test set. DATASET_BIAS_AND_LIMITATIONS.md.

## 21. External validation

**Not available** — no independent dataset was accessible in this project;
CP-AnemiC identified as the future candidate (EXTERNAL_VALIDATION.md).

## 22. Reproducibility

Deterministic (seed 42) throughout; fresh-process reloads reproduce predictions
and metrics exactly (V2/V3/V4 checks all PASS; two full end-to-end reruns
bit-identical). Reproduction steps: REPRODUCTION_GUIDE.md; environment lock:
environment_final.txt.

## 23. Security

Static audit of 30 source files: 0 blocking findings; no eval/exec/pickle/
shell=True/secrets; joblib used only on self-produced artifacts;
FINAL_SECURITY_AUDIT.{json,md} — PASS.

## 24. Data integrity

Raw dataset untouched; labels/Hb/splits unchanged; protected V1/V2/V3 artifacts
byte-identical (git-verified); no cross-split duplication —
FINAL_DATA_INTEGRITY.md: PASS.

## 25. Novelty and contributions

Evaluation/methodology contribution + negative results + robustness/QC analyses;
**not** a new biomarker or algorithm; no "first" claims. NOVELTY_AND_CONTRIBUTION.md;
literature verified in LITERATURE_VERIFICATION.md (10 sources).

## 26. Discussion

Three findings matter more than the headline number. (1) The leakage-safe
protocol cost points relative to optimistic published protocols but makes the
83.64% trustworthy as an internal estimate. (2) The F2-optimal posture buys
sensitivity with specificity — a program-level choice that should be explicit.
(3) Site shift dominates generalization risk: ranking survives one direction
(AUC 0.886) while fixed thresholds fail both — future work should target
site-normalization and per-site calibration rather than more features.

## 27. Conclusion

A rigorously evaluated, reproducible, leakage-audited classical-ML pipeline
achieves 83.64% test accuracy (92.26% ROC-AUC) for research screening of anemia
from conjunctival photographs on EYES-DEFY-ANEMIA, with honest negative results
on quality-feature augmentation and site transfer, and a documented research
quality-control mechanism. The ≥90% accuracy target was not achieved.

## 28. Future work

(1) External validation on CP-AnemiC (or equivalent) with a pre-registered label
mapping; (2) site normalization / per-site calibration; (3) acquisition standards
+ recapture loops using the QC score; (4) prospective collection with
device-diverse captures; (5) Hb regression as a secondary endpoint.

## References

`literature/final_references.csv` (R1–R10: Dimauro 2023; IEEE DataPort 2022;
Ramos-Soto 2025; Appiahene 2023; CP-AnemiC; Sehar 2025; Esfahani 2025; Wulandari
2024; ESAM repository; arXiv 1703.05913).

## Appendix — artifact map

V1: results/{lock,test_results,baseline_v1}; V2: results/V2_LOCKED_CONFIG.json,
final_v2_*, V2_FINAL_REPORT.md, v2_experiments/; V3: results/V3_*,
final_v3_*, results/v3/; V4: results/V4_*, results/v4/, V4_*.md; Final:
FINAL_MODEL_CONFIG.json, final_model.joblib, FINAL_REPRODUCIBILITY.json,
FINAL_RESULTS.csv, paper/; audits: FINAL_{LEAKAGE_AUDIT,SECURITY_AUDIT,
DATA_INTEGRITY,TEST_REPORT,ERROR_ANALYSIS,FEATURE_IMPORTANCE}.md;
governance: EXTERNAL_CODE_AUDIT.md, DATA_LICENSE_NOTES.md,
EXTERNAL_VALIDATION.md, NOVELTY_AND_CONTRIBUTION.md, CLEANUP_MANIFEST.md.
