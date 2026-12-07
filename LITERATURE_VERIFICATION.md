# LITERATURE_VERIFICATION.md — Literature verification before final write-up

Date: 2026-09-22 · Web verification performed (see `literature/final_references.csv`
for the source table). No fabricated references; every claim below is tied to a
verified source or explicitly marked as unverified.

## 1. Verified landscape

- **Dataset**: EYES-DEFY-ANEMIA (IEEE DataPort, DOI 10.21227/t5s2-4j73; Dimauro et
  al. 2023, R1/R2) — 218 conjunctival images with manual ROI masks; documented
  caveats (6 Italy subjects without forniceal ROI, Italy 93 without Hb) match our
  audit exactly.
- **Published baseline on this dataset**: Dimauro et al. report a colour-feature
  classical approach with F2 ≈ 86.4% (R1). Our V1 recorded test F2 0.9055 and
  V2/V3/V4 official test F2 0.8475 are **not directly comparable** (different
  split, threshold, and labelling details), and we do not claim superiority.
- **Other EYES-DEFY work**: Ramos-Soto et al. 2025 (R3, WHO sex-specific
  thresholds — the labelling we adopt); deep-learning studies (R6, R7) — out of
  our classical-ML scope, cited as context only.
- **Related datasets**: CP-AnemiC (R5) exists as an independent conjunctival
  pallor benchmark — the natural candidate for future external validation; it was
  **not** available in this project and was not used.
- **Related methodology**: pallor colour analysis with classical ML (R4, R10);
  AI anemia-detection reviews (R8).

## 2. Claims we CAN make (evidence-supported)

1. We reproduced the dataset's documented structure and label definition
   (R1/R2/R3) and independently audited it (pixel-level mask verification,
   duplicate audit).
2. We evaluated classical-ML pipelines with a leakage-safe patient-level protocol
   stricter than several published EYES-DEFY pipelines (e.g., R3 augments before
   splitting; ESAM R9 uses a flat random split).
3. We report a controlled negative result: 45 quality/spatial features did not
   improve dev-CV F2 over the colour baseline (288-config ablation).
4. We quantified site shift on this dataset (V4 site-held-out collapse) — we did
   not find a prior published site-held-out analysis of EYES-DEFY in our search;
   we claim this as **an observation on this dataset**, not a first-in-literature
   claim.
5. We verified that a correctness-predictability signal from quality features
   (dev-CV AUC 0.755, ExtraTrees) survives leakage-safe evaluation.

## 3. Claims we CANNOT make

- "First to …" anything (literature search was non-exhaustive; R5/R6/R7 show an
  active field).
- Clinical validity, diagnostic accuracy, or deployment readiness (no clinical
  data, no prospective design, research-only).
- Superiority over Dimauro et al. or Ramos-Soto et al. (different protocols).
- Novelty of handcrafted colour features themselves (established methodology R1/R4).

## 4. Novelty statement for the paper

The contribution is an **evaluation/methodology contribution** (leakage-safe
patient-level protocol, controlled ablations, site-robustness and reject-option
analyses on a public dataset) plus **documented negative results**, not a new
biomarker or a new algorithm.
