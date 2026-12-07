# V4_PRE_AUDIT.md — Pre-V4 audit of the completed V3 phase

Date: 2026-09-22 · Verdict: **PASS — V4 may begin** (no stop condition triggered).

## 1. V3 artifacts inspected (all present, internally consistent)

| Artifact | Status |
|---|---|
| `V3_FINAL_REPORT.md` | 22 sections; CV/test scopes labeled throughout |
| `V3_AUDIT.md` | pre-implementation audit present |
| `V3_MODEL_SELECTION.md` | pre-declared rule documented; outcome negative (baseline selected) |
| `V3_FEATURE_DICTIONARY.md` | 45 features defined with inference-availability + leakage-risk fields |
| `V3_QUALITY_ANALYSIS.md` | dev-only descriptive analysis; associational language used |
| `V3_ERROR_ANALYSIS.md` | post-hoc only, explicitly no retuning |
| `V3_DATA_INTEGRITY.md` | split/duplication/contamination checks recorded |
| `results/V3_LOCKED_CONFIG.json` | complete: 324-feature exact list, params, thr 0.15, seed, hashes, versions |
| `results/final_v3_test_results.json` | one-shot result matches V2 (46/55; TP20/TN26/FP6/FN3) as expected for identical config |
| `results/final_v3_reproducibility.json` | PASS |
| `results/final_v3_security_audit.json` | PASS (0 blocking) |
| `results/V3_ABLATION_RESULTS.csv` | 288 configs, 0 failures |
| V3 scripts (`v3_extract_quality.py`, `v3_experiments.py`, `v3_quality_analysis.py`, `v3_final.py`, `v3_repro_check.py`, `v3_security_audit.py`) | compile; deterministic seeds; no test access before freeze |

## 2. Verification checklist

| Item | Verification | Result |
|---|---|---|
| development/test split | frozen CSVs; 162/55; disjoint asserted on every `load_dev()` | PASS |
| patient-level separation | groups = patient_id in every StratifiedGroupKFold call; 1 image/subject | PASS |
| feature extraction | 45 new features from ROI pixels/mask only; leakage guard in `load_design` | PASS |
| leakage controls | no Hb/label/sex/age/country in features; selectors/scalers inside folds | PASS |
| threshold procedure | F2-argmax on pooled dev OOF only; grid documented | PASS |
| reproducibility | fresh-process PASS; two full reruns bit-identical (V3 phase) | PASS |
| security | static audit PASS; no eval/exec/pickle/shell=True | PASS |
| raw dataset integrity | `data/raw/**` read-only; no modification in any V3 code path | PASS |
| V2 protected artifacts | `git status` clean for all 9 protected files | PASS |

## 3. Known limitations carried into V4 (not blockers)

- Single small holdout; wide CIs (accuracy CI [71.7%, 91.1%]).
- Site confounding: quality variables differ strongly by country; prevalence differs
  by country (India 68/95 anemic vs Italy 23/122 usable) — motivates V4 site
  experiments.
- Correctness-predictability observation (AUC ≈ 0.72) from V3 was a single
  descriptive measurement, not a validated reject-option — V4 must verify it
  under leakage-safe CV.
- Test set (n=55) is now REPORTING-ONLY; all V4 development uses the dev cohort.

## 4. V4 plan (agreed scope)

1. Site/country robustness (India→Italy, Italy→India) on dev cohort only.
2. Grouped-CV stability re-verification of the frozen config (fold tables).
3. Quality-control / reject-option: leakage-safe correctness-predictability CV +
   retention-level analysis from dev OOF only.
4. Quality stratification (dev-derived thresholds only).
5. Controlled robustness ablation (5 scientifically motivated alternatives).
6. Evidence-based model decision (categories A–D), final freeze, closure audits,
   paper package, archive, commit.
