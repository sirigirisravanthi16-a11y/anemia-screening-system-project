# V3_DATA_INTEGRITY.md — Data integrity verification for the V3 phase

Date: 2026-09-22 · All checks executed against the repository as part of the V3 run.

## Original dataset

- `data/raw/dataset anemia/**` was **never modified** by V3 code (all V3 scripts
  open dataset files read-only via `cv2.imread` / `pd.read_csv`).
- Labels remain defined by WHO sex-specific Hb thresholds
  (`LABEL_DEFINITION.md`); no label, Hb value, or metadata row was rewritten.
  `data/processed/metadata.csv` is consumed as-is by V3 (via the frozen split CSVs).

## Checks performed (all verified in the V3 run)

| Check | Result |
|---|---|
| patient IDs preserved | 217 usable subjects (`india_NNN`/`italy_NNN`); V3 feature table rows = 217, one per subject; join with the V2 table on `patient_id` validated (`patient_id` unique on both sides) |
| labels unchanged | V3 reads `anemia_label` from the frozen split files; dev class counts 68/94, test 23/32 — identical to V2 |
| Hb values unchanged | `hb_g_dl` carried through metadata only; asserted absent from every feature matrix by the V2 leakage guard (reused in V3) |
| no duplicated subjects across splits | dev ∩ test = ∅ (asserted on every `vs.load_dev()` call, including all V3 runs) |
| no cross-split image duplication | 0 exact + 0 perceptual duplicate pairs across the whole dataset (audit `results/data_integrity/duplicate_report.csv`), hence none across splits |
| no test-set contamination | all V3 development steps (`v3_extract_quality.py` — 217 rows computed blind to split; `v3_quality_analysis.py`; `v3_experiments.py`; selection/freeze in `v3_final.py`) read only dev IDs; the test split is loaded for the first time inside the one-shot evaluation block, after `V3_LOCKED_CONFIG.json` was written |
| masks/ROIs available | V3 extraction skipped 0 subjects: all 217 palpebral ROIs loaded and yielded ≥500 valid px |
| feature extraction uses no target information | all 45 V3 features are functions of the ROI PNG pixels/mask only (see V3_FEATURE_DICTIONARY.md) |

## Split protocol (unchanged)

Frozen patient-level 75/25 holdout (seed 42, stratified country×label):
`data/processed/splits/dev_split.csv` (162) + `test_split.csv` (55). V3 created
**no new split**. One subject per image; all images of a patient share a fold by
construction (groups = patient_id in every `StratifiedGroupKFold` call).

## Verdict

**No integrity violations detected.** No stop condition (§26 of the V3 brief) was
triggered during the phase.
