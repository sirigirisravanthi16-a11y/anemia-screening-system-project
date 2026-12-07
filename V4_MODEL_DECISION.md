# V4_MODEL_DECISION.md — Evidence-based model decision

Date: 2026-09-22 · All evidence from DEVELOPMENT data only; the locked test set
was not read in V4 (machine-readable record: `results/V4_MODEL_DECISION.json`).

## Decision: **Category A + B** — baseline retained; research QC wrapper specified

- **A (robustness evidence, no model improvement)** — V2/V3 HistGB baseline
  remains the final model.
- **B (justified quality-control mechanism)** — the ExtraTrees QC score
  (correctness probability, dev-CV AUC 0.755) is specified as a research
  reject-option wrapper; default deployment reports quality status and recommends
  recapture at low QC; automatic silent rejection is NOT enabled.

Not category C: no V4 model beat the baseline on dev-OOF F2 (robustness ablation:
baseline F2 0.9270 vs alternatives 0.8449–0.9192; V3 ablation: best augmented
0.9229). Not category D: the experiments produced actionable, directional
evidence despite size limits.

## Evidence summary

| Experiment | Key result | Decision relevance |
|---|---|---|
| V4-1 Site robustness | India→Italy F2 0.625 (AUC 0.886); Italy→India F2 0.096 (AUC 0.582) vs within-site refs 0.955/0.843 | model is NOT site-robust → headline limitation; no site-specific tuning permitted (no per-site data to validate it) |
| V4-2 Grouped CV | pooled OOF F2 0.9270; folds 0.890–0.972, no fold anomaly | protocol stable; baseline confirmed |
| V4-3 Quality predictability | correctness AUC 0.755 (ExtraTrees), PR-AUC 0.951 | justifies QC wrapper (B) |
| V4-4 Reject option | accuracy among retained 0.877→0.923 at coverage 1.00→0.80; sensitivity stays ≥0.96 | QC mechanism removes FP-prone cases; research-only |
| V4-5 Quality strata | accuracy 0.741/0.926/0.963 across QC terciles | consistent with V4-3/4; descriptive |
| V4-6 Robustness ablation | no_clahe F2 0.889; forniceal ROI 0.845; +quality 0.919; +spatial 0.910; +both 0.896 — all < baseline 0.927 | baseline robust to small perturbations; alternatives worse → no model change |

## Why not replace the model with a V4 alternative

- Every alternative loses 1–8 F2 points on the same protocol; none offers a
  specificity/sensitivity trade sufficiently better to justify a change under
  the pre-declared V3 rule (applied unchanged as the fairest comparator).
- The QC wrapper adds decision-support value **without touching** the validated
  screening model — strictly safer than re-freezing a new configuration that has
  never seen a locked test.

## Final model

**Unchanged**: HistGradientBoosting (lr 0.1, ≤15 leaves), palpebral/full/clahe23,
324 features, no selector, threshold 0.15, seed 42 — refit on the 162 dev
subjects in `results/final_model.joblib`; configuration in
`results/FINAL_MODEL_CONFIG.json`; official test metrics carried over from the
frozen V2/V3 one-shot evaluation (accuracy 83.64%; F2 0.8475; ROC-AUC 0.9226).
