# REPRODUCTION_GUIDE.md — How to reproduce this research end-to-end

Python command convention in this project: **`py`** (Windows launcher; Python
3.13). All commands run from the repository root. Required packages:
`requirements_final.txt` (versions in `environment_final.txt`).

## 0. Obtain the dataset (license-restricted)

EYES-DEFY-ANEMIA is NOT redistributable — download it yourself:
1. IEEE DataPort account → https://ieee-dataport.org/documents/eyes-defy-anemia
2. Extract to `data/raw/dataset anemia/` (layout: `India/<Number>/…`, `Italy/<Number>/…`).

## 1. Metadata + labels

```bash
py src/build_metadata.py
```
→ `data/processed/metadata.csv` (217 usable; WHO sex-specific Hb thresholds;
Italy #93 excluded).

## 2. V1 baseline features + sweep (optional historical step)

```bash
py src/extract_features.py       # data/features/features_{roi}.csv (92 feats)
py src/train_classifiers.py      # results/cv_results.csv, results/lock.json
```

## 3. V2 expanded feature tables

```bash
py src/v2_extract_features.py    # 54 tables, 324 feats each
```

## 4. V2 staged search (resumable; ~hours)

```bash
py -u src/v2_search.py           # results/v2_experiments/dev_cv_results.csv (checkpointed)
```
Checkpointed: safe to stop/restart; completed tasks are skipped.

## 5. V2 freeze + one-shot test (single use of the test set)

```bash
py -u src/v2_final_eval.py       # results/V2_LOCKED_CONFIG.json, final_v2_* artifacts
py -u src/v2_repro_check.py      # -> results/final_v2_reproducibility.json (PASS)
```

## 6. V3 quality/spatial features + ablation (dev only)

```bash
py -u src/v3_extract_quality.py  # 45 new features x 217 subjects
py -u src/v3_quality_analysis.py # dev-only descriptive analysis + plots
py -u src/v3_experiments.py      # 288-config ablation -> results/V3_ABLATION_RESULTS.csv
py -u src/v3_final.py            # selection + freeze + ONE-SHOT test (final time)
py -u src/v3_repro_check.py
py -u src/v3_security_audit.py
```

## 7. V4 robustness + QC + final freeze

```bash
py -u src/v4_experiments.py      # site/QC/reject/strata/robustness -> results/v4/ + V4_*.csv
py -u src/v4_final.py            # decision, FINAL_MODEL_CONFIG.json, final_model.joblib,
                                 # importance, paper tables/figures
py -u src/final_repro_check.py   # -> results/FINAL_REPRODUCIBILITY.json (PASS)
py -u src/final_test_suite.py    # 12 checks -> FINAL_TEST_REPORT.md (must be PASS)
py -u src/v2_security_audit.py   # -> results/FINAL_SECURITY_AUDIT.json (PASS)
```

## 8. Demonstration

```bash
py scripts/run_demo.py           # research screening output for one dev row
```

## 9. Verification checklist (what "reproduced" means)

- `results/v2_experiments/dev_cv_results.csv` regenerated with identical keys and
  identical OOF metrics (deterministic seed 42; verified during V3/V4).
- `results/V3_ABLATION_RESULTS.csv` identical (288 rows).
- `results/v4/dev_oof_table.csv` identical predictions.
- FINAL_REPRODUCIBILITY.json = PASS; FINAL_TEST_REPORT.md verdict PASS.
- The locked test result must equal: accuracy 0.8364 (46/55), F2 0.8475,
  sensitivity 0.8696, specificity 0.8125, ROC-AUC 0.9226.

## Notes

- All splits/thresholds/seeds are recorded inside the JSON configs; do not edit
  them to "improve" results — any change must go through a new pre-registered
  experiment phase.
- Runtime: full V2 search dominates (hours); V3 ≈ 10 min; V4 ≈ 5 min on a
  modern 8-core machine.
