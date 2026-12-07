# V3_AUDIT.md — Pre-implementation audit for the V3 Quality-Aware Classical ML phase

Date: 2026-09-22 · Phase: V3 (quality/spatial feature ablation) · V2 frozen and untouched.

## 1. Existing pipeline summary (as inspected, not assumed)

Run order (from `README.md`, verified against sources):

| Stage | Script | Output |
|---|---|---|
| metadata + labels | `src/build_metadata.py` | `data/processed/metadata.csv` (217 usable; Italy #93 excluded, no Hb) |
| V1 features | `src/extract_features.py` | `data/features/features_{palpebral,forniceal,combined}.csv` (92 feats) |
| V1 search | `src/train_classifiers.py` | `results/cv_results.csv`, `results/lock.json` |
| V1 final | `src/final_eval.py` | `results/test_results.json`, `results/final_model.joblib` |
| V2 expanded features | `src/v2_extract_features.py` | `data/features/v2_features_{roi}__{mask}__{prep}.csv` (54 tables, 324 feats each) |
| V2 search | `src/v2_search.py` | `results/v2_experiments/` (staged A–E, 13,590 rows), `best_config.json` |
| V2 freeze + one-shot test | `src/v2_final_eval.py` | `results/V2_LOCKED_CONFIG.json`, `final_v2_*` artifacts, `V2_FINAL_REPORT.md` |

Key mechanics verified in source:

- **Image loading** (`v2_extract_features.load_roi`): ROI PNG read with
  `cv2.IMREAD_UNCHANGED`; alpha channel = manual mask; `mask = (alpha>0) & any(rgb>0)`;
  rejected if <500 valid px. Original JPGs are not needed.
- **Mask variants** (`mask_variants`): `full` (as provided), `eroded` (9×9 ellipse),
  `central` (centroid ellipse, 0.5×bbox extent) — each with a ≥500 px fallback to full.
- **Preprocessing** (`apply_preprocess`): raw / clahe18 / clahe23 (CLAHE on L channel,
  8×8 tiles) / wb (gray-world) / illumnorm (p90 scaling) / denoise (bilateral).
- **Feature generation** (`extract_cropped`): bbox-cropped image+mask; per-channel
  percentile blocks for RGB/normalized-RGB/HSV/Lab (mean, std, median, min, max, 9
  percentiles, IQR, skew, kurtosis, CV), hue circular stats, chromatic ratios/diffs,
  gray mean/entropy, `blur_lapvar` (Laplacian variance **inside mask**),
  center-vs-edge gray/sat, `mask_area_frac`, `mask_aspect`, 3×3 bbox grid gray/sat,
  GLCM (32-level, 4 offsets × 3 distances, gray + Lab-L), LBP(8,1)-uniform 10-bin
  histogram → **324 features**.
- **Patient IDs**: `patient_id` strings `india_NNN` / `italy_NNN`; one row per subject
  (1 image per subject — grouping is trivially safe but still enforced via groups).
- **Splits**: frozen once by `v2_search.ensure_split_csvs` →
  `data/processed/splits/{dev,test}_split.csv`; patient-level 75/25, seed 42,
  stratified country×label; `load_dev()` asserts disjointness on every use.
- **CV**: 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)` on the dev
  partition; scaler/selector/SMOTE inside folds; threshold = argmax F2 over a 0.05–0.95
  grid on **dev OOF** predictions only.
- **Model space**: LogisticRegression, LinearSVM, RBFSVM, RandomForest, ExtraTrees,
  XGBoost, HistGB, KNN, DecisionTree, GaussianNB, QDA (all sklearn/xgboost classical).

## 2. Existing feature groups (V2, 324 total)

| Block | Count |
|---|---|
| rgb_r/g/b + nrgb_r/g/b stats (9 ch × 19 stats) | 171 |
| hsv_h/s/v stats (3 × 19) | 57 |
| lab_l/a/b stats (3 × 19) | 57 |
| lab pairwise diffs (3 × 19) | 57 → (deduplicated block totals; actual table = 324 feature columns) |
| chromatic ratios/diffs (6), hue circular (3), gray (2) | 11 |
| spatial center-edge (2), mask geom (2), grid 3×3 (18) | 22 |
| GLCM gray + Lab-L (2 × 5) | 10 |
| LBP bins | 10 |

Already present and reusable as **quality proxies**: `blur_lapvar`, `gray_mean`,
`gray_entropy`, `mask_area_frac`, `mask_aspect`. V3 must add the *missing* quality
dimensions (clipping, dynamic range, saturation/brightness dispersion, bbox fill,
compactness, occupancy) and *systematic* spatial color statistics, without duplicating
existing columns.

## 3. Existing V2 configuration (locked, immutable)

- Model: HistGradientBoostingClassifier(lr 0.1, max_leaf_nodes 15, default depth)
- ROI: palpebral · Mask: full · Preprocessing: clahe23 · Selector: none · SMOTE: no
- Threshold: 0.15 (dev-OOF F2-optimal) · Seed: 42
- Dev-CV: F2 0.9270, acc 0.8765 · **Final test (n=55): acc 0.8364 (46/55), F2 0.8475,
  recall 0.8696, specificity 0.8125, ROC-AUC 0.9226; TP 20 / TN 26 / FP 6 / FN 3**
- V2 test errors (9): 3 FN (india_018/043/055), 6 FP (india_048/069/083,
  italy_006/020/028 — the Italy FPs all have `mask_area_frac = 1.0` and very low
  `blur_lapvar`).

## 4. Existing split protocol

217 usable subjects → 162 dev (68 anemic / 94 non) + 55 test (23/32), patient-level,
country×label stratified, seed 42. V3 uses **the same frozen split files**; no new
split is created. All V3 experimentation happens on dev; the 55 test subjects are read
only at step 18 (one-shot), never before.

## 5. Files modified (planned for V3)

| File | Change |
|---|---|
| `src/v3_extract_quality.py` | **new** — V3 quality/spatial feature extraction (reuses `load_roi`, `mask_variants`, `apply_preprocess` from `v2_extract_features`) |
| `src/v3_experiments.py` | **new** — quality analysis + ablation A–F + model selection + freeze + one-shot test |
| `src/v3_repro_check.py` | **new** — fresh-process reproducibility (mirrors `v2_repro_check.py`) |
| `src/v2_security_audit.py` | **reused as-is** (output path parameterized to `final_v3_security_audit.json`) |
| docs | **new**: `V3_AUDIT.md`, `V3_FEATURE_DICTIONARY.md`, `V3_QUALITY_ANALYSIS.md`, `V3_MODEL_SELECTION.md`, `V3_ERROR_ANALYSIS.md`, `V3_DATA_INTEGRITY.md`, `V3_FINAL_REPORT.md` |

## 6. Files intentionally untouched

- `data/raw/**` (original dataset, read-only)
- `data/processed/metadata.csv`, `data/processed/splits/*`
- `data/features/v2_features_*.csv`
- All V2 result artifacts: `results/V2_LOCKED_CONFIG.json`, `results/final_v2_model.joblib`,
  `results/final_v2_test_results.json`, `results/final_v2_confusion_matrix.png`,
  `results/final_test_errors.csv`, `results/V1_V2_COMPARISON.csv`,
  `results/final_v2_reproducibility.json`, `results/final_v2_security_audit.json`,
  `V2_FINAL_REPORT.md`
- V1/V2 scripts (`src/extract_features.py`, `src/train_classifiers.py`,
  `src/final_eval.py`, `src/v2_search.py`, `src/v2_final_eval.py`, …) — reused, not edited
  (except `v2_security_audit.py` gaining an optional output-path argument, backwards-compatible).

## 7. Potential reuse points

1. `v2_extract_features.load_roi / mask_variants / apply_preprocess` — identical image
   semantics for V3 features ⇒ V3 features join V2 tables 1:1 on `patient_id`.
2. `v2_search` infrastructure: `load_dev/load_design/aligned_arrays`, `run_cv`,
   `metrics_at`, `best_f2_threshold`, `make_selector`, `model_space` — imported, not copied.
3. Frozen split CSVs — no re-splitting.
4. Wilson-CI helper and one-shot test pattern from `v2_final_eval.py`.
5. Security-audit machinery from `v2_security_audit.py`.

## 8. V3 experimental design (ablation)

Feature groups (joined to the V2 palpebral/full/clahe23 table on `patient_id`):

- **G0** — V2 baseline features (324)
- **G1** — G0 + image-quality (13 new: brightness/contrast/dynamic range/clipping/
  saturation dispersion/entropy-extra etc., computed inside the mask on the same
  clahe23 image)
- **G2** — G0 + ROI/mask-quality (8 new: bbox fill ratio, bbox dims, valid px count,
  compactness (4π·area/perimeter²), extent, occupancy quartiles)
- **G3** — G0 + G1-quality + G2-quality
- **G4** — G0 + spatial color (24 new: 2×2 quadrants of the mask bbox ∩ mask ×
  {RGB mean/std/median} — plus left/right and top/bottom aggregates folded into the
  quadrant definitions where redundant)
- **G5** — G0 + image-quality + ROI-quality + spatial color (full V3 set, 45 new)

Protocol (identical for A–F): dev cohort only; 5-fold StratifiedGroupKFold(seed 42)
over patients; models {LogisticRegression, LinearSVM, RBFSVM, RandomForest, ExtraTrees,
HistGB, XGBoost, KNN}; selectors {none, mutual_info@k∈{30,60}} fitted inside folds;
threshold from dev OOF only; reported as mean ± std across folds + pooled-OOF metrics.

Experiment A is the V2-equivalent baseline re-run under this exact protocol (same
feature table, same folds, same seed) so every delta is attributable to the added
feature groups, not to protocol drift.

Selection rule (fixed before seeing results): highest pooled dev-OOF F2 among configs
whose OOF recall ≥ 0.85 and OOF specificity ≥ 0.70 (screening-sane operating region);
ties broken by balanced accuracy, then by the smaller feature group (parsimony).
Only after freezing `results/V3_LOCKED_CONFIG.json` is the 55-subject test set read,
once.

Stop conditions carried over from the brief: any test contact before freeze, patient
leakage, unverifiable labels, or missing ROIs abort the phase with a report instead of
a silent fix.
