# V2_FINAL_REPORT.md — V2 staged-search model: lock, one-shot test evaluation, and closure

Generated 2026-09-22 · All numbers are **actual outputs** of `results/` artifacts
(seed 42; nothing hard-coded or estimated). Companion to `FINAL_REPORT.md` (V1).

---

## 1. Executive summary

The V2 staged classical-ML search (13,590 configurations across stages A–E,
`results/v2_experiments/model_selection_table.csv`) selected a
**HistGradientBoosting** model on **palpebral / full-mask / CLAHE-2.3** features
(no feature selector, decision threshold 0.15) with **development-CV F2 = 0.927**.
After freezing the configuration, it was fitted on the 162-patient development
partition and evaluated **exactly once** on the untouched 55-patient test set:

| Final test (n = 55) | Value |
|---|---|
| **Accuracy** | **0.8364 — 46/55 = 83.64%** |
| Accuracy target ≥ 90% | **NOT ACHIEVED** |
| F2 | 0.8475 |
| Recall / sensitivity | 0.8696 (20 of 23 anemic detected; **3 missed**) |
| Specificity | 0.8125 (26 of 32 non-anemic correctly cleared) |
| ROC-AUC | 0.9226 |

**Metric-label warning (step 10):** V2's dev-CV F2 = 92.7% is a cross-validation
score, **not** accuracy, and **not** a test-set number. Final test accuracy is
**83.64%** (46/55), stated exactly and not rounded up. Likewise V1's F2 = 90.55%
must never be quoted as "90.6% accuracy" — V1 test accuracy was 78.18%.

Compared with V1 on the same test protocol, V2 **improves accuracy
(83.64% vs 78.18%), specificity (81.3% vs 62.5%), and ROC-AUC (0.923 vs 0.893)**
at the cost of recall (87.0% vs 100%): V1 flagged every anemic subject but
produced many false alarms; V2 is far more specific while still catching 20 of 23
anemic subjects. The F2-optimal trade-off moved from "miss no one" toward a more
balanced operating point. Whether that trade is preferable depends on the
screening context; this is a research screening model, **not a medical
diagnostic system**.

---

## 2. What was done (steps 1–12)

| Step | Artifact | Result |
|---|---|---|
| 1 Freeze config | `results/V2_LOCKED_CONFIG.json` | locked from `results/v2_experiments/best_config.json` (sha256 `d5788811…`), timestamped, incl. params, seed, CV metrics, dataset info, software versions |
| 2 Test-set integrity | `results/final_test_integrity.json` | train/test subject overlap = **0**; cross-split duplicate pairs = **0**; `test_used_for_tuning` = **false** |
| 3 Fit locked model | `results/final_v2_model.joblib` | fitted on 162 dev patients (68 anemic), 324 features, self-contained for inference |
| 4 One-shot test | `results/final_v2_test_results.json`, `results/final_v2_confusion_matrix.png` | single evaluation, metrics below |
| 5 Accuracy target | inside step-4 JSON | 46/55 = **83.64%** → **NOT ACHIEVED** (never rounded up) |
| 6 Confidence intervals | inside step-4 JSON | Wilson 95% CIs (below) |
| 7 Confusion matrix | `results/final_v2_confusion_matrix.png` | TP 20 · TN 26 · FP 6 · FN 3 |
| 8 Error analysis | `results/final_test_errors.csv` | 9 misclassified subjects, post-hoc only |
| 9 V1 vs V2 | `results/V1_V2_COMPARISON.csv` | CV vs test metrics explicitly labeled |
| 10 Metric hygiene | this report | every metric labeled with its scope |
| 11 Reproducibility | `results/final_v2_reproducibility.json` | **PASS** — model reloaded in a fresh process, predictions identical |
| 12 Security audit | `results/final_v2_security_audit.json` | **PASS** — 19 source files, 0 blocking findings |

No model, threshold, feature, or split was changed after the one-shot evaluation.

---

## 3. Locked configuration (step 1)

```json
{
  "model": "HistGradientBoostingClassifier",
  "model_parameters": { "lr": 0.1, "md": null, "mln": 15 },
  "roi": "palpebral",
  "mask_variant": "full",
  "preprocessing": "clahe23",
  "selector": "none",
  "k": 0,
  "smote": false,
  "decision_threshold": 0.15,
  "random_seed": 42
}
```

`md = null` means sklearn's default (no `max_depth` limit); `lr` = learning rate;
`mln` = max leaf nodes. Inference pipeline: `StandardScaler → HistGB`
(HistGB is in the project's `SCALER_OK` set; the scaler is fitted on dev only).

Development-CV metrics of the locked configuration (5-fold StratifiedGroupKFold,
seed 42, dev partition only — **not** test metrics): F2 0.9270 · accuracy 0.8765 ·
balanced accuracy 0.8895 · recall 0.9706 · specificity 0.8085 · ROC-AUC 0.8914 ·
precision 0.7857 · F1 0.8684 · threshold 0.15 chosen on OOF dev predictions.

Stage E ensembles (soft-voting F2 0.912, stacking 0.900 dev-CV) did **not** beat
the single model and were rejected — see `results/v2_experiments/`.

---

## 4. Test-set integrity (step 2) — `results/final_test_integrity.json`

| Check | Value |
|---|---|
| train/dev subjects | 162 |
| test subjects | 55 |
| subject-ID overlap | **0** |
| exact duplicate pairs (whole dataset, pixel SHA-256) | 0 |
| perceptual near-duplicate pairs (ahash/dhash ≤ 8/256, whole dataset) | 0 |
| cross-split duplicate pairs | **0** |
| `configuration_locked_before_test` | true |
| `test_used_for_tuning` | **false** |

The test images were never used for feature selection, preprocessing selection,
hyperparameter selection, threshold selection, model selection, or ensemble
selection. Labels are absent from the feature matrix by a hard assertion in the
loader (`v2_search.load_design` leakage guard). Split provenance: frozen
patient-level 75/25 holdout (seed 42, stratified country × label) in
`data/processed/splits/{dev,test}_split.csv`; 1 subject (italy_093, missing Hb)
excluded before splitting, so 162 + 55 = 217.

---

## 5. Final test results (steps 4–7) — `results/final_v2_test_results.json`

Test set: 55 subjects (23 anemic, 32 non-anemic; India 24, Italy 31).

| Metric (label: **final test**, n = 55) | Value |
|---|---|
| Accuracy | **0.836364 — 46/55 = 83.64%** |
| Balanced accuracy | 0.841033 |
| Precision | 0.769231 |
| Recall / sensitivity | 0.869565 |
| Specificity | 0.812500 |
| F1 | 0.816327 |
| F2 | 0.847458 |
| ROC-AUC | 0.922554 |

Confusion matrix (threshold 0.15):

|  | pred non-anemic | pred anemic |
|---|---|---|
| **actual non-anemic** | TN = 26 | FP = 6 |
| **actual anemic** | **FN = 3** | TP = 20 |

**Accuracy target (step 5):** 46/55 = **83.64%** → **ACCURACY TARGET: NOT
ACHIEVED**. Stated exactly; not rounded or described as ≈90%.

**Confidence intervals (step 6, Wilson 95%):**

| Quantity | Estimate | Wilson 95% CI |
|---|---|---|
| Accuracy | 46/55 = 83.64% | [71.74%, 91.14%] |
| Sensitivity | 20/23 = 86.96% | [67.87%, 95.46%] |
| Specificity | 26/32 = 81.25% | [64.69%, 91.11%] |

Small-sample limitation: with n = 55 the intervals are wide (the accuracy CI
spans ~19 percentage points); the point estimates should not be treated as
precise generalization figures, and the CI for sensitivity still includes
values below 70%.

**Screening discussion (step 7):** for a screening intent, the 3 false negatives
matter most: 3 of 23 anemic subjects (13.0%) would be missed at this operating
point — worse than V1's zero missed cases. The 6 false positives (18.8% of
non-anemic) are referrals for confirmatory Hb testing. The 0.15 threshold was
locked from development OOF data before the test evaluation; no re-tuning is
permitted after the one-shot test. This model is **not a medical diagnostic
system** and outputs are research-grade screening signals only.

---

## 6. Error analysis (step 8) — `results/final_test_errors.csv` (post-hoc only)

9 misclassified subjects:

| subject | true | pred | prob | error type | mask_area_frac | blur_lapvar |
|---|---|---|---|---|---|---|
| india_018 | 1 | 0 | 0.130 | false negative | 0.131 | 2736 |
| india_043 | 1 | 0 | 0.110 | false negative | 0.307 | 191 |
| india_055 | 1 | 0 | 0.009 | false negative | 0.149 | 134 |
| india_048 | 0 | 1 | 0.839 | false positive | 0.140 | 1711 |
| india_069 | 0 | 1 | 0.726 | false positive | 0.149 | 1428 |
| india_083 | 0 | 1 | 0.926 | false positive | 0.177 | 1298 |
| italy_006 | 0 | 1 | 0.995 | false positive | 1.000 | 41 |
| italy_020 | 0 | 1 | 0.408 | false positive | 1.000 | 48 |
| italy_028 | 0 | 1 | 0.551 | false positive | 1.000 | 63 |

Observations (descriptive only; **no model change was made from them**):

- All 6 false positives are **non-anemic India males** or low-blur Italy images;
  the three Italy FPs have `mask_area_frac = 1.000` (no usable alpha mask →
  whole-image statistics instead of tight conjunctiva) and very low blur
  variance (40–63 vs ≥130 for all others), i.e. unusual capture/segmentation
  quality rather than typical palpebral tissue.
- The 3 false negatives are anemic India males with very low anemia
  probabilities (0.009–0.130) — these look like genuinely atypical colorometry
  for their Hb status, consistent with known limits of conjunctival pallor
  assessment in dark-pigmented conjunctiva.
- The errors cluster by country/sex, hinting at domain shift (India vs Italy
  capture conditions) that patient-level CV only partially covers.

The CSV additionally records country/sex for research analysis; identifiers are
non-sensitive pseudonymous dataset IDs.

---

## 7. V1 vs V2 (steps 9–10) — `results/V1_V2_COMPARISON.csv`

| Metric (scope) | V1 (recorded, test n=55) | V2 (one-shot, test n=55) |
|---|---|---|
| Model | LogisticRegression (20 MI feats, CLAHE, thr 0.25) | HistGB (all 324 feats, CLAHE-2.3, thr 0.15) |
| **Accuracy (test)** | **0.7818** | **0.8364** |
| **F2 (test)** | 0.9055 | 0.8475 |
| **Recall (test)** | 1.0000 | 0.8696 |
| **Specificity (test)** | 0.6250 | 0.8125 |
| **ROC-AUC (test)** | 0.8927 | 0.9226 |
| Dev-CV F2 (selection-time only) | 0.932 ± 0.030 | 0.927 |

Reading rules (step 10), enforced everywhere in this report:

- V1 "90.55% F2" ≠ "90.6% accuracy"; V1 test **accuracy** was **78.18%**.
- V2 dev-CV **F2** 92.7% ≠ test accuracy; V2 test **accuracy** is **83.64%**
  (46/55).
- CV metrics are model-selection evidence; only the test row is final
  generalization evidence.

Honest claim: on this test set V2 **is better on accuracy (+5.5 pp),
specificity (+18.8 pp) and ROC-AUC (+0.030)**; V1 is better on recall (1.000 vs
0.870) and F2 (0.906 vs 0.847). The statement is limited by the single small
holdout and overlapping confidence intervals.

---

## 8. Reproducibility (step 11) — `results/final_v2_reproducibility.json`

- `results/final_v2_model.joblib` reloaded in a **fresh Python process**
  (`src/v2_repro_check.py`) and rerun on the same 55 test subjects:
  **reproducibility = PASS** — every metric and the confusion matrix identical
  to the recorded one-shot results.
- Additionally, two independent end-to-end reruns of `src/v2_final_eval.py`
  produced bit-identical results (modulo timestamps); the pipeline is fully
  deterministic (seed 42 everywhere; no unseeded MI selection, unlike V1).

## 9. Security audit (step 12) — `results/final_v2_security_audit.json`

Static scan of all 19 project source files (`src/v2_security_audit.py`):

- hardcoded secrets / API keys / credentials / tokens: **none**
- unsafe pickle loading (`pickle.load/loads`, `marshal`): **none**
  (`joblib.load` is used only on this project's own artifacts)
- arbitrary code execution (`eval`/`exec`/`compile`/`os.system`/`shell=True`): **none**
- path-traversal literals / destructive FS calls outside `results/`, `data/`: **none**

**Verdict: PASS** (0 blocking; 1 informational — the idiomatic
`__import__("hashlib")` in `src/build_metadata.py`, reviewed and justified).

## 10. Artifact index

```
results/V2_LOCKED_CONFIG.json            step 1  frozen configuration (+ hash, env, timestamp)
results/final_test_integrity.json        step 2  split/duplicate/leakage verification
results/final_v2_model.joblib            step 3  fitted locked pipeline (self-contained)
results/final_v2_test_results.json       steps 4-6  one-shot metrics, counts, target, CIs
results/final_v2_confusion_matrix.png    step 7  confusion-matrix figure
results/final_test_errors.csv            step 8  9 post-hoc error records
results/V1_V2_COMPARISON.csv             step 9  V1 vs V2, scopes labeled
results/final_v2_reproducibility.json    step 11 PASS
results/final_v2_security_audit.json     step 12 PASS
results/v2_final_eval_log.txt            console log of the closure run
results/v2_experiments/                  search artifacts (model_selection_table.csv,
                                         best_config.json, threshold_tables.csv, dev CV)
src/v2_final_eval.py                     steps 1-9 (+11 scaffold), deterministic
src/v2_repro_check.py                    step 11 fresh-process checker
src/v2_security_audit.py                 step 12 static audit
```

## 11. Conclusions and limitations

1. The V2 search closed with a single locked configuration; the ≥90% test
   accuracy target was **not achieved** (83.64%, 46/55).
2. V2 improves accuracy/specificity/ROC-AUC over V1; V1 remains better for a
   miss-nothing screening posture. Operating-point choice (threshold) drives
   this trade-off and was fixed before testing, as required.
3. The evidence base is one 55-subject holdout: Wilson CIs are wide; no
   external validation; results are dataset- and capture-condition-dependent
   (notable India/Italy error clustering).
4. Post-hoc error patterns (mask coverage = 1.0 and low blur variance in three
   errors) suggest capture/segmentation quality as a research direction — for a
   future, separately validated iteration only.
5. This is a research screening tool, **not a medical diagnostic system**; it
   must not be used for clinical decisions.
