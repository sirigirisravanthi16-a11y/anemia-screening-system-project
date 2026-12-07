# LABEL_DEFINITION.md — Anemia ground-truth labels

## Hb source
- Laboratory-measured hemoglobin values shipped with the EYES-DEFY-ANEMIA dataset
  (IEEE DataPort, DOI 10.21227/t5s2-4j73), files `India/India.xlsx` (sheet `Foglio1`,
  column `Hgb`) and `Italy/Italy.xlsx` (sheet `Foglio1`, column `Hgb`).
- Column verified by inspection; the loader asserts these columns exist rather than guessing.

## Hb units
- Grams per deciliter (g/dL). Verified ranges: India 7.6–17.1, Italy 7.0–17.4 — consistent
  with clinical Hb in g/dL.

## Anemia threshold (documented, not invented)
- **Anemic: Hb < 12.0 g/dL for females; Hb < 13.0 g/dL for males** (WHO anemia definition
  for non-pregnant adults).
- This is the same sex-specific labeling adopted by prior work on this dataset
  (Ramos-Soto et al. 2025, *Sci Rep*) for the Indian subset where sex is known.
- For the **Italian subset, sex is provided** in `Italy.xlsx` (M/F), so the sex-specific
  threshold is applied there as well.
- Pregnancy status is not available in either subset; the WHO non-pregnant thresholds are
  therefore used uniformly, which is documented as a limitation.
- Age handling: none — all subjects are adults; no age-adjusted pediatric thresholds apply.

## Excluded samples
- Italy `Number` 93: `Hgb = "_"`, note "Hgb not available", marked `ELIMINATO` by the
  dataset authors → excluded from all supervised tasks (image/ROIs retained in raw data).
- No other exclusions. The 15 Italian comma-decimal Hb values (e.g. `15,1`) are parsed to
  floats, not dropped.
- Subjects missing a specific ROI type are excluded only from experiments requiring that
  ROI type (Italy 1, 35, 54, 58, 75, 109 lack forniceal/combined; India 7 lacked palpebral
  under a misspelled filename, recovered).

## Rationale / source
- WHO. *Haemoglobin concentrations for the diagnosis of anaemia and assessment of severity*
  (WHO/NMH/NHD/MNM/11.1): <12 g/dL non-pregnant women, <13 g/dL men.
- Prior EYES-DEFY-based studies apply the same thresholds for this dataset.

## Leakage guard
- `hb_g_dl` and any Hb-derived quantity other than the binary `anemia_label` are never
  passed to the classifier as features. The feature matrix is built exclusively from image
  content inside the ROI masks. Sex/country/age are recorded as metadata and are **not**
  used as model features in the main experiments (they are used only for stratification).
