# V3_FINAL_REPORT.md — Quality-Aware Classical ML (V3): ablation, freeze, one-shot test

Generated 2026-09-22 · All numbers are actual outputs of `results/` artifacts
(seed 42). V2 artifacts were not modified. Companion to `V2_FINAL_REPORT.md`.

## 1. Executive summary

V3 asked whether **image-quality, ROI/mask-quality, and systematic spatial color
features** add value to the V2 handcrafted color features for classical-ML anemia
screening under the same leakage-safe patient-level protocol. We ran a 288-config
ablation (6 feature groups × 8 classical models × 2 param sets × 3 selectors) on
the 162-subject development cohort with 5-fold StratifiedGroupKFold, selected a
candidate with a pre-declared dev-only rule, froze it, and evaluated it **once**
on the untouched 55-subject test set.

**Finding: no quality/spatial augmentation improved pooled dev-OOF F2 over the
V2-equivalent baseline** (best augmented 0.9229 vs baseline 0.9270). The
pre-declared rule therefore selected the baseline configuration as V3, and the
one-shot test result equals V2's: **accuracy 83.64% (46/55), F2 0.8475,
sensitivity 0.8696, specificity 0.8125, ROC-AUC 0.9226** — 3 false negatives,
6 false positives. The ≥90% accuracy target was **not achieved** (and V3 did not
change the outcome). The scientific conclusion is a rigorous negative result:
the added information is largely redundant with existing color statistics and
partly site-confounded. This is a **research screening** model, not a medical
diagnostic system.

## 2. Dataset

EYES-DEFY-ANEMIA (IEEE DataPort, DOI 10.21227/t5s2-4j73); 217 usable subjects
(India 94, Italy 123 after excluding Italy #93, no Hb). One original eye
photograph and manually segmented ROI PNGs per subject (alpha channel = mask).
V3 computed features on the **palpebral** ROI, full mask, clahe23 preprocessing —
the locked V2 viewpoint. Originals were never modified.

## 3. Label definition

Anemia = Hb < 12 g/dL (female) / < 13 g/dL (male) (WHO, non-pregnant), from
laboratory Hb shipped with the dataset. Details and exclusions:
`LABEL_DEFINITION.md`. Hb itself is never a feature.

## 4. V2 baseline (frozen)

HistGradientBoosting (lr 0.1, ≤15 leaves), palpebral/full/clahe23, no selector,
threshold 0.15; dev-CV F2 0.9270; **test: accuracy 83.64% (46/55), F2 0.8475,
recall 0.8696, specificity 0.8125, ROC-AUC 0.9226** (TP 20/TN 26/FP 6/FN 3).
All V2 artifacts untouched (§15 of V2_FINAL_REPORT.md lists them).

## 5. V3 hypothesis

Quality and spatial-distribution variables describe *how well captured* the ROI
is and *where within it* color statistics originate. If errors concentrate in
poor-quality or atypical-geometry ROIs (V2's error profile suggested they do),
quality-aware features should reduce them. The experiment tests whether this
translates into better patient-level CV — not whether univariate associations
exist.

## 6. V3 feature engineering

45 new features (full definitions in `V3_FEATURE_DICTIONARY.md`):

- **Image quality (13)**: brightness mean/std/p05/p95, RMS contrast, dynamic
  range, clipped-high/low fractions, low/high-intensity fractions, saturation
  mean/std, 64-bin luma entropy.
- **ROI/mask quality (8)**: bbox width/height, valid-pixel count, bbox fill
  ratio, extent, compactness (4πA/P²), occupancy quartiles over 8 horizontal
  bands.
- **Spatial color (24)**: 2×2 bbox quadrants ∩ mask × {RGB mean/std/median,
  HSV-S mean, Lab a* mean, Lab b* mean}.

All computed from the clahe23 image with the same mask convention as V2;
inference-available; no target-derived information; no NaNs (sparse quadrants
filled with the subject's own whole-mask statistic).

## 7. Quality-feature analysis (dev only)

- Strong univariate label associations: `qs_q4_rgb_std` r=−0.69, `qs_q4_lab_b_mean`
  r=−0.67, `qs_q2_sat_mean` r=−0.54 (all p<1e-5) — anemic ROIs are flatter in
  color and less saturated, consistent with pallor **and** with the existing
  color features, i.e. partially redundant information.
- Correct vs incorrect (baseline OOF): 35/45 features differ (p<0.05); a
  correctness classifier from quality variables reaches AUC ≈ 0.72 — real
  error-prediction signal, not exploited for tuning.
- Associational language only; no causal claims. Full tables/plots:
  `V3_QUALITY_ANALYSIS.md`, `results/v3/quality_analysis/`.

## 8. Spatial feature analysis

Quadrant statistics carry the strongest univariate signal of the three new
blocks (bottom-right RGB std, per-quadrant Lab b*). In the multivariate ablation,
however, experiment E (+spatial) matched but did not beat the baseline
(0.9229 vs 0.9270 OOF F2); the quadrant color means overlap heavily with the
global and grid statistics already present in G0.

## 9. Ablation study

`results/V3_ABLATION_RESULTS.csv` (288 rows, checkpointed, 0 failures).
Best per experiment (pooled dev OOF):

| Exp | Group (new feats) | Best model | OOF F2 | OOF recall | OOF spec | OOF AUC |
|---|---|---|---|---|---|---|
| A | baseline (0) | HistGB | **0.9270** | 0.9706 | 0.8085 | 0.8914 |
| B | +img-q (13) | RandomForest | 0.9229 | 0.9853 | 0.7447 | 0.8946–0.9074 |
| C | +ROI-q (8) | RandomForest | 0.9229 | 0.9853 | 0.7447 | 0.8946–0.9074 |
| D | +both-q (21) | RandomForest | 0.9229 | 0.9853 | 0.7447 | 0.8946–0.9074 |
| E | +spatial (24) | RandomForest | 0.9229 | 0.9853 | 0.7447 | 0.8946–0.9074 |
| F | +all (45) | RandomForest | 0.9229 | 0.9853 | 0.7447 | **0.9074** |

Fold-std for the selected config: F2 ±0.029 (baseline) vs ±0.020–0.022
(RandomForest variants). Experiment A reproduces the V2 stage-B row exactly,
confirming protocol parity.

## 10. Classical ML models tested

LogisticRegression, LinearSVM, RBFSVM, RandomForest, ExtraTrees, HistGB, XGBoost,
KNN (sklearn/xgboost only; 2 fixed param sets each). No neural networks,
pretrained models, or deep feature extraction anywhere in V3.

## 11. Cross-validation protocol

5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)`, groups =
patient_id (1 image/subject; still enforced). Scaling, MI feature selection, and
(model fitting) inside training folds only. Thresholds from pooled dev-OOF only.
Development cohort only (n=162). Reported: pooled OOF metrics + per-fold std.

## 12. Model-selection protocol

Pre-declared rule (`V3_MODEL_SELECTION.md`): among OOF recall ≥ 0.85 and
specificity ≥ 0.70, max OOF F2 → tie-break balanced accuracy → fewer added
features. Outcome: **experiment A / HistGB / none / thr 0.15** (244 configs were
screening-sane; the baseline topped the F2 ranking). No hidden experiments; the
full table and the threshold-sensitivity grid (F2 plateau 0.10–0.15) are shipped.

## 13. Locked V3 configuration

`results/V3_LOCKED_CONFIG.json` (+ `results/final_v3_model.joblib`, fitted on the
162 dev subjects): model HistGB (lr 0.1, md null, mln 15); ROI palpebral; mask
full; preprocessing clahe23; feature groups: G0 only (324 features — exact list
embedded in the JSON); selector none; threshold 0.15 (dev-OOF F2-argmax); seed 42;
dev-subject-ID SHA-256 and code SHA-256 hashes; software versions; timestamp.
`quality_features_improved_dev_cv: false` recorded explicitly.

## 14. Final test protocol

One-shot, after freeze: the 55 locked test subjects were loaded for the first
time inside the evaluation block; predictions computed once with the frozen
pipeline and threshold; no post-hoc changes of any kind.

## 15. Final V3 test results

`results/final_v3_test_results.json` (+ `final_v3_confusion_matrix.png`,
`final_v3_test_errors.csv`):

| Metric (final test, n=55) | Value | Wilson 95% CI |
|---|---|---|
| Accuracy | **0.836364 — 46/55 = 83.64%** | [0.7174, 0.9114] |
| Balanced accuracy | 0.841033 | — |
| Precision | 0.769231 | — |
| Sensitivity/recall | 0.869565 | [0.6787, 0.9546] |
| Specificity | 0.812500 | [0.6469, 0.9111] |
| F1 | 0.816327 | — |
| F2 | 0.847458 | — |
| ROC-AUC | 0.922554 | — |
| TP/TN/FP/FN | 20/26/6/3 | — |

## 16. V2 vs V3 comparison

`results/V1_V2_V3_COMPARISON.csv` (CV and test scopes explicitly separated):

| Version | CV F2 | Test accuracy | Test sensitivity | Test specificity | Test F2 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| V1 | 0.932 | 0.7818 | 1.0000 | 0.6250 | 0.9055 | 0.8927 |
| V2 | 0.9270 | 0.8364 | 0.8696 | 0.8125 | 0.8475 | 0.9226 |
| V3 | 0.9270 | 0.8364 | 0.8696 | 0.8125 | 0.8475 | 0.9226 |

V3 = V2 on test **by construction** (identical frozen configuration selected on
dev CV). CV F2 is never labeled accuracy anywhere in this report.

## 17. Error analysis

`V3_ERROR_ANALYSIS.md`: all 9 V2 errors persist; 0 corrected; 0 new — the
expected consequence of an identical configuration. Quality variables *describe*
the error regime (low-saturation, low-dispersion ROIs; whole-canvas Italy masks)
but did not and cannot fix it post-hoc.

## 18. Reproducibility

`results/final_v3_reproducibility.json`: **PASS** — `final_v3_model.joblib`
reloaded in a fresh process, inference rerun on the same 55 subjects, every
metric and the confusion matrix identical.

## 19. Security audit

`results/final_v3_security_audit.json`: **PASS** — 25 source files scanned
(including all V3 scripts), 0 blocking findings, 1 informational
(`__import__("hashlib")` in `src/build_metadata.py`, reviewed and justified).

## 20. Limitations

1. Single 55-subject holdout; wide Wilson CIs (accuracy CI spans ~19 pp).
2. Site confounding: capture conditions and label prevalence differ by country;
   country-stratified splitting mitigates but does not eliminate this.
3. Quality variables were too redundant with existing color features to add CV
   value in this cohort; a site-normalized or multi-center dataset would be
   needed to test their true worth.
4. One ROI (palpebral) and one mask/preprocessing viewpoint were studied, matching
   the V2 winner; other viewpoints were not re-ablated.
5. Small per-fold class counts make per-fold metrics noisy (pooled OOF is the
   primary basis for decisions).

## 21. Was >90% accuracy achieved?

**No.** Final test accuracy is **83.64% (46/55)**, reported exactly. No split,
threshold, feature, label, or protocol was manipulated toward 90%; the ablation
was allowed to return a negative result.

## 22. Recommended next research step

Pursue **acquisition-robustness** rather than more features: (a) a
quality-conditioned or reject-option analysis (use the observed
correctness-predictability AUC ≈ 0.72 to abstain on low-quality captures, with a
separately validated dev protocol), and/or (b) site-held-out validation (train
India ↔ test Italy) to quantify the site confound directly. Both require new
data collection or at minimum a pre-registered protocol before any further
locked-test use; the current 55-subject test set should be considered spent for
selection purposes.
