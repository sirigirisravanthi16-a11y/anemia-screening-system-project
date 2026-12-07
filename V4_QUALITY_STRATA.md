# V4_QUALITY_STRATA.md — Performance across quality strata (development only)

Date: 2026-09-22 · Strata = **dev-derived terciles** of the ExtraTrees QC score
(correctness probability; dev-CV AUC 0.755). Thresholds are OOF-quantiles of the
development cohort; no test information. The frozen model's OOF predictions are
evaluated per stratum. Artifact: `results/v4/quality_strata.csv`.

## Strata (n=162; 54 per tercile)

| Stratum | n | Anemic | Accuracy | Sensitivity | Specificity | F2 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| low QC | 54 | 28 | 0.741 | 1.000 | 0.462 | 0.909 | 0.718 |
| medium QC | 54 | 25 | 0.926 | 0.960 | 0.897 | 0.945 | 0.902 |
| high QC | 54 | 15 | 0.963 | 0.933 | 0.974 | 0.933 | 0.942 |

## Findings

1. **Performance rises monotonically with QC stratum** (accuracy 0.741 → 0.926 →
   0.963; ROC-AUC 0.718 → 0.902 → 0.942): the QC score separates a genuinely
   less-reliable regime from a well-behaved one — consistent with the V3
   correctness-predictability observation, now shown as stratified performance.
2. **Low-QC stratum behaviour**: sensitivity remains 1.000 but specificity
   collapses (0.462) — errors there are false alarms, not missed anemia. A
   recapture request at "low" quality would remove mostly unnecessary referrals.
3. **Sample-size caution**: 54 subjects/stratum and only ~20 total errors — each
   stratum contains 4–13 errors; differences between adjacent strata are within
   binomial noise. These are descriptive strata, **not** validated operating
   thresholds.
4. **Stratum definition caveat**: tercile cuts are dataset-specific (they encode
   this cohort's quality distribution, and indirectly its site mixture); they
   must be re-derived on any new cohort.

## Relation to the reject option

This stratification is the coarse view of the same signal as
V4_REJECT_OPTION.md (retention curve). Both use dev-derived thresholds only.
Neither was used to modify the screening model; the final model remains the
frozen V2/V3 configuration with the QC wrapper specified as research tooling.
