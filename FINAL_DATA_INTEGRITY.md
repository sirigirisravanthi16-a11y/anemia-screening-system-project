# FINAL_DATA_INTEGRITY.md — Final data integrity audit

Date: 2026-09-22 · Verdict: **PASS**.

| Check | Verdict | Evidence |
|---|---|---|
| Raw dataset untouched | **PASS** | `data/raw/dataset anemia/**` opened read-only everywhere; no pipeline code writes to `data/raw` |
| Metadata unchanged | **PASS** | `data/processed/metadata.csv` consumed as-is; 218 rows incl. the documented no-Hb subject |
| Labels unchanged | **PASS** | WHO sex-specific thresholds; 40-row spot check in the final test suite (check B) |
| Hb values unchanged | **PASS** | parsed once at metadata build; carried as read-only column |
| Original splits unchanged | **PASS** | `data/processed/splits/{dev,test}_split.csv` created once (V2 phase) and never rewritten; dev IDs SHA-256 recorded in configs |
| Test cohort unchanged | **PASS** | same 55 subjects across V2/V3 evaluations; never modified |
| V2/V3 protected artifacts unchanged | **PASS** | `git status` clean for all 9 protected V2 files + all V3 artifacts (V4 wrote only new `V4_*`/`FINAL_*` files) |
| No duplicate subjects across splits | **PASS** | dev ∩ test = ∅ (asserted every run) |
| No cross-split image duplication | **PASS** | 0 exact / 0 perceptual duplicate pairs dataset-wide (pixel-SHA256 + ahash/dhash) |
| No accidental dataset modification | **PASS** | final test suite re-verified split sizes, label consistency, and feature-table row integrity |

## Cohort accounting

| Cohort | Subjects | Anemic | Non-anemic | India | Italy |
|---|---|---|---|---|---|
| Development | 162 | 68 | 94 | 71 | 91 |
| Locked test | 55 | 23 | 32 | 24 | 31 |
| Total usable | 217 | 91 | 126 | 95 | 122 |

Italy #93 excluded (no Hb, flagged ELIMINATO by dataset authors).
