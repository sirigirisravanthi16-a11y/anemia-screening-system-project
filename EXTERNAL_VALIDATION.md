# EXTERNAL_VALIDATION.md — External validation status

Date: 2026-09-22 · Verdict: **External validation was not available.**

## Search performed

- Project documentation and dataset resources were reviewed for any independent
  anemia/eye-image dataset present in the workspace: none exists (only the
  EYES-DEFY-ANEMIA archive and the ESAM reference-code zip).
- A literature check (LITERATURE_VERIFICATION.md) identified **CP-AnemiC**
  (Appiahene et al., Mendeley Data, R5) as the natural independent candidate:
  a public conjunctival-pallor dataset (Ghana, children) with ML benchmarks.

## Why it was not used

- The dataset is not present in the project; downloading it solely to report an
  additional number was judged out of scope for this closure phase (no access
  agreement was in place at freeze time).
- Population/acquisition mismatch (children, different site/camera/lighting)
  would make cross-dataset transfer a new research question requiring its own
  pre-registered protocol, not a plug-in evaluation.

## Rule compliance

Per the closure brief: the frozen model was **not** re-evaluated on any external
data, and the locked 55-subject test set remains the official test result
(reporting-only). The absence of external validation is recorded as the primary
generalization limitation in FINAL_RESEARCH_REPORT.md and
DATASET_BIAS_AND_LIMITATIONS.md.

## Recommended path

A future validation cycle should: (1) obtain CP-AnemiC (or equivalent) under its
license; (2) freeze the model (already done: FINAL_MODEL_CONFIG.json);
(3) pre-register the mapping of its labels to the WHO definition; (4) evaluate
once, reporting full confusion-matrix metrics with CIs.
