# V3_ERROR_ANALYSIS.md — Post-hoc comparison of V2 vs V3 test errors

Date: 2026-09-22 · Post-hoc descriptive analysis only. **Nothing was retuned.**

## Context

The pre-declared V3 selection rule (dev CV only) selected the V2-equivalent
configuration (HistGB, palpebral/full/clahe23, selector none, threshold 0.15),
because no quality-augmented group improved pooled dev-OOF F2. The one-shot test
evaluation of V3 therefore produced **exactly the V2 predictions**: accuracy
46/55 = 83.64%, TP 20 / TN 26 / FP 6 / FN 3 (verified identical confusion
matrix; predictions equal on all 55 subjects).

## V2 vs V3 error accounting (locked test, n=55)

| Category | Subjects |
|---|---|
| V2 errors that remain in V3 | india_018, india_043, india_048, india_055, india_069, india_083, italy_006, italy_020, italy_028 (all 9) |
| V2 errors corrected by V3 | none |
| New V3 errors | none |

False negatives (3): india_018, india_043, india_055 — unchanged.
False positives (6): india_048, india_069, india_083, italy_006, italy_020,
italy_028 — unchanged.

## Quality/ROI characteristics of the errors (from `results/final_v3_test_errors.csv`)

- The 6 FPs include the three Italy subjects with `mask_area_frac = 1.000`
  (no usable alpha crop → whole-canvas statistics) and very low `blur_lapvar`
  (41–63), consistent with the V2 finding that acquisition/segmentation outliers
  drive those false alarms.
- The 3 FNs are anemic India males with very low predicted probabilities
  (0.009–0.130) and low-brightness, low-saturation profiles — the appearance
  regime identified in V3_QUALITY_ANALYSIS.md as least reliable.
- Dev-OOF analysis showed quality features separate correct vs incorrect subjects
  (AUC ≈ 0.72 for a correctness classifier), i.e. error *prediction* has signal,
  but incorporating quality features into the classifier did not reduce errors
  in CV — the information is redundant with existing color features and partly
  site-confounded.

## Screening-posture note

At the frozen operating point, 3/23 anemic subjects (13.0%) are missed and 6/32
non-anemic (18.8%) are flagged for confirmatory Hb testing. V1 (recall 1.000,
specificity 0.625) remains the miss-nothing alternative; V2/V3 sit at a more
balanced point. This is a research screening model, **not a medical diagnostic
system**.

## Guardrail statement

This analysis used the test set only after V3 was frozen, is descriptive, and
triggered no model, threshold, or feature changes.
