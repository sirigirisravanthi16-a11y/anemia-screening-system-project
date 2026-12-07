# NOVELTY_AND_CONTRIBUTION.md — What is and is not novel in this project

Date: 2026-09-22 · Cautious language; grounded in LITERATURE_VERIFICATION.md.

## 1. Reproduced from existing literature

- The EYES-DEFY-ANEMIA dataset structure, metadata mapping, and label definition
  (WHO sex-specific Hb thresholds) — reproduced per R1/R2/R3.
- Handcrafted conjunctival colour features (RGB/HSV/Lab statistics, High-Hue-Ratio,
  gray entropy/brightness) — established methodology (R1/R4/R9); our
  implementation is independent but the ideas are not new.
- CLAHE on the L channel for illumination robustness — standard technique (also
  used by R9).

## 2. Implementation contribution

- A complete, deterministic, resumable classical-ML pipeline (V1→V4) with
  pixel-verified ROI handling, frozen patient-level splits, in-fold scaling/
  selection, dev-OOF threshold selection, and automated leakage/security/
  reproducibility audits — engineering, not new science.
- The 45-feature quality/spatial block with documented inference-availability.

## 3. Experimental contribution (observations on this dataset)

- A **288-config controlled ablation** (feature groups × models × selectors)
  under one identical protocol.
- **Site-held-out quantification** on EYES-DEFY: India→Italy F2 0.625 and
  Italy→India F2 0.096 vs within-site OOF references 0.955/0.843 — direct
  evidence of site-shift sensitivity (we did not find a prior equivalent analysis
  of this dataset in our search; we do not claim "first").
- **Quality-predictability verification**: correctness-of-prediction from
  inference-available quality features at dev-CV ROC-AUC 0.755 (ExtraTrees;
  PR-AUC 0.951 vs base rate 0.877), independently confirming the V3 observation
  (≈0.72) under leakage-safe CV.
- **Reject-option curve**: accuracy among retained cases rises monotonically as
  coverage drops (0.877@100% → 0.923@79.6% coverage; specificity 0.809→0.899).

## 4. Negative results (reported, not hidden)

- Quality/spatial features did **not** beat the colour baseline on pooled dev-OOF
  F2 (0.9229 vs 0.9270); the V2 configuration was retained.
- The ≥90% test-accuracy target was **not** achieved (83.64%).
- Site transfer collapses — the pipeline is **not** site-robust in its current
  form.
- No external validation was available.

## 5. Potentially useful observations

- Errors concentrate in a quality-identifiable regime (QC tercile accuracy
  0.741/0.926/0.963) → acquisition standards + recapture loops are a practical
  direction.
- The 6 Italy whole-canvas masks (`mask_area_frac = 1.0`) with low blur variance
  co-occur with false positives — a data-quality flag worth fixing at the source.

## 6. What cannot be claimed as novel

- Any biomarker discovery (colour-pallor association is long-established).
- Clinical validity or diagnostic performance claims.
- Algorithmic novelty (all models are standard sklearn/xgboost estimators).
- The dataset itself (IEEE DataPort, R2).

## Contribution statement for the paper

"We evaluated a leakage-safe, patient-level classical-ML pipeline for
non-invasive anemia screening on a public conjunctival dataset, quantified its
sensitivity to acquisition/site variation, verified a quality-based
correctness-predictability signal, and report a rigorously controlled negative
result for quality/spatial feature augmentation."
