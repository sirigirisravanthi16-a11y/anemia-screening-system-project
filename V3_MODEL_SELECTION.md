# V3_MODEL_SELECTION.md — Candidate selection on development CV only

Date: 2026-09-22 · The locked 55-subject test set was **not read** during any part
of this selection.

## 1. Search space (identical protocol across experiments A–F)

| Dimension | Values |
|---|---|
| Feature groups | A baseline (324) · B +img-quality (13) · C +ROI-quality (8) · D +both (21) · E +spatial (24) · F +all 45 |
| Models (8) | LogisticRegression, LinearSVM, RBFSVM, RandomForest, ExtraTrees, HistGB, XGBoost, KNN |
| Param sets | 2 fixed per model (the V2 winner's HistGB params included verbatim); hyperparameters deliberately held small — the treatment variable is the feature GROUP |
| Selectors | none · mutual_info(k=30) · mutual_info(k=60), fitted inside training folds only |
| CV | 5-fold StratifiedGroupKFold(shuffle=True, random_state=42), patient-level groups, dev cohort (n=162) |
| Threshold | F2-argmax on pooled dev-OOF probabilities, 0.05–0.95 grid, per config |
| Configs run | 6 × 8 × 2 × 3 = **288** (0 failures) |

## 2. Pre-declared selection rule

> Among configs with pooled dev-OOF **recall ≥ 0.85** and **specificity ≥ 0.70**
> (screening-sane region: keep missed-anemia bounded while retaining usable
> specificity), select the highest pooled dev-OOF **F2**. Ties broken by (1) higher
> OOF balanced accuracy, then (2) smaller number of added features (parsimony).

The rule was fixed and written before the ablation results were inspected. It does
not reward accuracy alone, which would push toward threshold choices that ignore
false negatives in a screening context.

## 3. Outcome (dev OOF)

Best pooled dev-OOF F2 per experiment:

| Experiment | Best model | Selector | thr | OOF F2 | OOF recall | OOF spec | OOF acc | OOF AUC |
|---|---|---|---|---|---|---|---|---|
| A baseline | HistGB | none | 0.15 | **0.9270** | 0.9706 | 0.8085 | 0.8765 | 0.8914 |
| B +img-q | RandomForest | none / MI-30 | 0.25/0.20 | 0.9229 | 0.9853 | 0.7447 | 0.8457 | 0.8946/0.9074 |
| C +ROI-q | RandomForest | none / MI-30 | 0.25/0.20 | 0.9229 | 0.9853 | 0.7447 | 0.8457 | 0.8946/0.9074 |
| D +both-q | RandomForest | none / MI-30 | 0.25/0.20 | 0.9229 | 0.9853 | 0.7447 | 0.8457 | 0.8946/0.9074 |
| E +spatial | RandomForest | none / MI-30 | 0.25/0.20 | 0.9229 | 0.9853 | 0.7447 | 0.8457 | 0.8946/0.9074 |
| F +all | RandomForest | MI-30 | 0.20 | 0.9229 | 0.9853 | 0.7447 | 0.8457 | **0.9074** |

**No augmented group improved pooled dev-OOF F2 over the baseline** (best augmented
0.9229 vs baseline 0.9270). The RandomForest-augmented configs trade ~0.06 spec for
~0.015 recall and slightly higher AUC; they do not dominate the baseline.

### Selected candidate

Applying the rule: **experiment A, HistGB(lr 0.1, md None, mln 15), selector none,
threshold 0.15** — i.e. the V2-equivalent configuration, re-validated under the V3
protocol (its OOF metrics reproduce the V2 stage-B row exactly, confirming protocol
parity). `quality_features_improved_dev_cv = false` is recorded in
`results/v3/model_selection.json`.

The full per-experiment ablation table is `results/V3_ABLATION_RESULTS.csv`
(288 rows). Nothing was hidden: all failures (none), all groups, and the complete
threshold sensitivity grid (`results/v3/threshold_sensitivity.csv`, 19 rows) are
included.

## 4. Threshold sensitivity (selected config, dev OOF)

| thr | F2 | recall | spec | accuracy |
|---|---|---|---|---|
| 0.10 | 0.927 | 1.000 | 0.745 | 0.846 |
| **0.15** | **0.927** | **0.971** | **0.809** | **0.877** |
| 0.20 | 0.908 | 0.941 | 0.809 | 0.865 |
| 0.30 | 0.893 | 0.912 | 0.819 | 0.858 |

The F2 plateau at thr 0.10–0.15 supports 0.15 as the dev-chosen operating point;
the grid was generated from the same OOF probabilities and never touched test data.

## 5. Honest statement of what V3 is

Because the rule selected the baseline, **V3's frozen configuration equals the V2
configuration**, and its one-shot test result is expected to match V2's (it does —
46/55, identical confusion matrix). The scientific contribution of V3 is therefore
negative but rigorous: *adding image-quality, ROI-quality, and systematic spatial
color statistics did not improve patient-level CV screening performance in this
cohort beyond the V2 feature set*, despite plausible univariate associations
(documented in V3_QUALITY_ANALYSIS.md).
