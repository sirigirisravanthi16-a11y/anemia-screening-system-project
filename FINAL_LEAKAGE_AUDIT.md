# FINAL_LEAKAGE_AUDIT.md — Final independent leakage audit

Date: 2026-09-22 · Method: code inspection of every pipeline stage + automated
checks (test suite items F/G, integrity artifacts) + artifact review.

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Hb in features? | **PASS** (absent) | leakage guard asserts no `hb` column; feature lists in V2/V3/FINAL configs contain none |
| 2 | Anemia label in features? | **PASS** (absent) | same guard; `anemia_label` in NON_FEATURE_COLS |
| 3 | Country in features? | **PASS** (absent) | `country` in NON_FEATURE_COLS; used only for stratification/strata analysis |
| 4 | Sex in features? | **PASS** (absent) | in NON_FEATURE_COLS; label derivation uses sex only via WHO Hb thresholds (defined ground truth, not a feature) |
| 5 | Age in features? | **PASS** (absent) | in NON_FEATURE_COLS |
| 6 | Test data used in feature selection? | **PASS** (no) | all selectors (MI) fitted inside training folds of the dev cohort; V3 ablation + V4 QC used dev only |
| 7 | Test data used in threshold selection? | **PASS** (no) | thresholds from pooled dev OOF grid (0.05–0.95); V2/V3/FINAL configs record the procedure |
| 8 | Test data used in model selection? | **PASS** (no) | V2 staged search, V3 selection rule, V4 decision: dev-OOF only; test loaded only in one-shot evaluations / never in V4 |
| 9 | Patient overlap (dev/test)? | **PASS** (0) | asserted on every `load_dev()`; test-suite check C |
| 10 | Duplicate images? | **PASS** (0 pairs) | pixel-SHA256 + ahash/dhash audit over all 218 subjects: 0 exact, 0 perceptual |
| 11 | Preprocessing fitted outside folds? | **PASS** (no) | CLAHE is parameter-free fixed transform (no fitting); StandardScaler inside Pipeline folds |
| 12 | Scaling fitted outside folds? | **PASS** (no) | scaler inside every CV Pipeline |
| 13 | Imputation fitted outside folds? | **PASS** (none used) | NaN→0 constant, not data-derived; no learned imputer |
| 14 | Feature selection fitted outside folds? | **PASS** (no) | `SelectKBest` inside folds; dev-OOF row confirms parity |
| 15 | SMOTE before split? | **PASS** (no) | SMOTE never used in V2/V3/V4 winning configs; where tested (V2 stage C) it was inside folds |
| 16 | Post-hoc test tuning? | **PASS** (none) | V2→V3→V4 configs unchanged after each one-shot eval; V4 never read the test set |
| 17 | Target-derived features? | **PASS** (none) | all 324+45 features are pixel/mask functions (dictionaries document each) |

## Overall verdict

**PASS — 17/17 checks.**

Known residual caveats (documented, not violations): country-correlated
acquisition differences mean some features co-vary with site (site confounding —
analyzed in V4, not used as a feature); the test set has been used three times
for *final reporting* (V1/V2, V2/V3 lock, none in V4) and is now reporting-only.
