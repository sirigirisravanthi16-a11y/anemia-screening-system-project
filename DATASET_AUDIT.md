# DATASET_AUDIT.md — EYES-DEFY-ANEMIA

Machine-readable companion: `results/DATASET_AUDIT.csv` (values computed by
`src/dataset_audit.py`). Generated 2026-09-21.

## Inventory (verified from files)

| Item | Value |
|---|---|
| Total files in `data/raw/dataset anemia/` | 865 |
| Total images (jpg + png) | 862 (218 original jpg + 644 ROI png) |
| Subjects (folders with jpg + metadata row) | 218 |
| India subjects | 95 (folders 1–95) |
| Italy subjects | 123 (folders 1–123) |
| Metadata rows (India.xlsx + Italy.xlsx) | 218 (95 + 123) |
| Missing Hb | 1 (Italy #93, `Hgb="_"`, note "Hgb not available", marked ELIMINATO) |
| Usable subjects (Hb ok) | 217 |
| Anemic (WHO: Hb<12 F / <13 M) | 91 (India 68, Italy 23) |
| Non-anemic | 126 (India 27, Italy 103) |
| Exact duplicate files | 2 (India/8 `(1)` copies; excluded from pipeline, kept in raw) |
| Unreadable images | 0 (all decode; benign libpng iCCP CRC warnings on some files) |
| Unmatched images / metadata rows | 0 / 0 (folder Number ↔ Excel `Number` bijection per country) |
| Missing palpebral ROI | 0 after recovery (India #7 stored as `..._papebral.png` typo) |
| Missing forniceal ROI | 6 (Italy 1, 35, 54, 58, 75, 109 — forniceal not exposed, per official dataset card) |
| Missing combined ROI | same 6 Italy subjects |
| Inconsistent patient IDs | resolved: Italy folders ≥93 use `T_xx` filenames whose T-number ≠ folder number; mapping is folder number = Excel `Number` |
| Italian comma-decimal Hb values parsed | 15 (e.g. `15,1` → 15.1) |

## Class distribution (usable n=217)

| Subset | Anemic | Non-anemic | % anemic |
|---|---|---|---|
| India | 68 | 27 | 71.6% |
| Italy | 23 | 103 | 18.3% |
| Combined | 91 | 126 | 41.9% |

Country is a strong confounder (India much more anemic and darker conjunctival
photography); the holdout is therefore stratified on **country × label** so both
splits reflect both populations.

## Data-quality actions taken

- Hb parsed with comma-decimal handling; Italy #93 excluded from supervised tasks.
- Duplicate `(1)` PNG copies excluded from feature extraction (byte-identical to originals).
- ROI filename typos (`palplebral`, `papebral`) recovered by name normalisation.
- ROI alpha masks validated: opaque, non-black region ≥ 500 px (no degenerate masks found).
- 16-bit PNGs (a minority of Italy ROIs) normalised to 8-bit on load; raw files untouched.
- Raw tree never written to; all derived data under `data/processed`, `data/features`,
  `data/splits`, `results/`.
