# AUDIT_REPORT.md — Codebase & Dataset Inspection (pre-implementation)

Date: 2026-09-21 · Project: ML-only anemia screening from EYES-DEFY conjunctival images

Workspace found in state: **only two ZIP archives, no prior project code**.

## 1. What was in the workspace

| Item | Content |
|---|---|
| `archive (4).zip` | EYES-DEFY-ANEMIA dataset (IEEE DataPort, DOI 10.21227/t5s2-4j73) |
| `ESAM-main.zip` | External reference repository (github.com/SunilkumarAdapa/ESAM) |

No pre-existing Python pipeline, notebooks, or results were present, so there is no legacy
training code to reuse; the audit below covers (a) the dataset as delivered and (b) the
external reference code that was inspected for methodology only.

## 2. Dataset audit (verified from files, not assumed)

Extraction: both ZIPs were extracted read-only. The dataset now lives under
`data/raw/dataset anemia/` and is never modified. All generated artifacts go to
`data/processed/`, `data/splits/`, `data/features/`, `results/`.

| Audit item | Value | Notes |
|---|---|---|
| Total files | 865 | 1 docx, 2 xlsx, 218 jpg, 644 png |
| Original images (.jpg) | 218 | India 95, Italy 123 |
| Subject folders | 220 dirs | India 96 dirs (95 with jpg), Italy 124 dirs (123 with jpg); the extra dir in each country holds the xlsx |
| ROI PNGs | 644 | forniceal 212, forniceal_palpebral 211(+1 typo variant), palpebral 216 (+1 typo variant) |
| Metadata rows | India 95, Italy 123 | Excel sheets named `Foglio1`, columns: `Number, Hgb, Gender, Age, Note` |
| Missing Hb | 1 | Italy Number 93: `Hgb = "_"`, note "Hgb not available", flagged `ELIMINATO` |
| Exact duplicate files | 2 | `India/8/20200124_202947_forniceal_palpebral(1).png` and `..._palpebral(1).png` are byte-identical copies of the un-suffixed files |
| Unreadable images | 0 | all 862 images decode (OpenCV emits benign `iCCP: CRC` warnings on some PNGs) |
| Unmatched images | 0 | every jpg folder matches one Excel `Number` row (1–95 India, 1–123 Italy) |
| Missing forniceal/combined ROI | 6 | Italy Numbers 1, 35, 54, 58, 75, 109 — matches the official note "forniceal conjunctiva not exposed" |
| Missing palpebral ROI | 1 | India Number 7 — file exists as `..._papebral.png` (typo, recovered programmatically) |
| Inconsistent patient IDs | resolved | Italy folders 1–27/31–92 keep `N.png` naming; folders ≥93 use `T_xx_<date>` names whose T-number ≠ folder number (e.g. folder 93 → `T_62_...`). Mapping by **folder number = Excel `Number`** per official IEEE DataPort instructions |
| Sex-specific anemia labels (WHO) | India: 68 anemic / 27 non; Italy (Hb<12 uniform): 22 anemic / 85 non | Italy has 16 rows with unusable/missing Hb (1 missing + 15 comma-decimal values that were parsed) |
| Italian Hb decimal commas | 15 rows | e.g. `15,1` → 15.1; parsed to float |
| Italy extra columns | `Unnamed: 5..8` | free-text annotations ("ELIMINATO", "Segmentato da Michele"); not used as features |

### ROI file format (verified by pixel probe)

Each ROI PNG is an **RGBA image on an 800×1067 canvas**: the **alpha channel is a binary
hand-drawn mask** (0/255; the forniceal file of India/1 also contains 63-valued edge pixels),
and the RGB channels contain the **original photograph content** inside the mask (black
outside). The ROI PNGs are therefore segmented cutouts + mask in one file. The original
photos (up to 2988×3984) are not needed for ROI-based feature extraction.

## 3. External reference code (ESAM-main) — methodology only

Relevant files inspected: `Gradio_app/Feature_extraction.py`, `Gradio_app/RF_model/model.py`,
notebooks (`xgb-git-notebook.ipynb`, `random-forest-git-notebook.ipynb`,
`lightgbm-git-notebook.ipynb`, `dt-git-notebook.ipynb`), feature CSVs in
`anemia_csv_file/` and `EyeDefy Data/`.

- Features used by ESAM: per-channel RGB/HSV/Lab means, High-Hue-Ratio (fraction of hue>0.95
  pixels), grayscale Shannon entropy, mean brightness, four 3×3 gray-window statistics
  (g1–g4), computed inside the provided ROI mask after CLAHE.
- ESAM's split: 188 train / 22 test rows (≈90/10) with no evidence of country-stratified or
  patient-level reasoning; a `random_state` split of a flat table.
- ESAM's notebooks train XGBoost/RF/LightGBM/DT, including **Hb regression** (`Hgb` as target).

What we reuse **conceptually**: CLAHE color constancy, HHR, gray entropy/brightness, and the
idea of computing features strictly inside the provided ROI mask. What we do **not** reuse:
its code, its split, its MedSAM/DeepLab components (deep-learning segmentation — excluded by
project scope), and its results.

## 4. Published-baseline context (verified from literature)

- Original EYES-DEFY work (Dimauro et al. 2023, *Biomed. Signal Process. Control* 81:104489)
  reports **F2 ≈ 86.4%** for a colour-feature approach — this is an **F2-score**, not accuracy.
- The dataset card (IEEE DataPort) documents: 218 subjects, folder number = Excel `Number`,
  the 6 Italy folders without forniceal ROI, and patient 93 without Hb.
- Ramos-Soto et al. 2025 (*Sci Rep* 15:44142) label with WHO sex-specific thresholds
  (<12 women / <13 men) for the Indian set and Hb<12 for Italy, arriving at 217 usable images
  (126 non-anemic / 91 anemic); their protocol augments **before** the 80/20 split
  (flip-variants of one patient can land in both sides) — a leakage pattern we explicitly avoid.

## 5. Methodological decisions locked by this audit

1. **Label definition**: anemia = Hb < 12 g/dL for females, < 13 g/dL for males (WHO;
   used by prior EYES-DEFY-based work). Sex-specific labels applied where sex is known.
   Full rationale in `LABEL_DEFINITION.md`.
2. **Patient-level splitting**: one image per subject ⇒ each subject is one group; split is
   stratified group split; country is stratified alongside the label.
3. **ROI strategies evaluated separately**: palpebral, forniceal, combined. Subjects missing a
   given ROI type are excluded from that ROI's experiment (documented per experiment).
4. **Feature selection, preprocessing (scaler), threshold optimization** happen inside CV on
   training folds only. The test set is used exactly once at the end.
5. **No deep learning** anywhere; segmentation is the dataset-provided manual alpha mask.
6. The two duplicate `(1)` PNG files and the two xlsx/docx are ignored by the pipeline;
   the `papebral`/`palplebral` typos are recovered by name normalization.

## 6. Reuse / modify / remove summary

| Component | Decision |
|---|---|
| Dataset ZIPs | Reuse as-is (read-only) |
| ESAM feature ideas (CLAHE, HHR, entropy, gray stats) | Reuse conceptually, independent implementation |
| ESAM MedSAM/DeepLab/U-Net assets | Remove from scope (deep segmentation excluded) |
| ESAM notebooks' split protocol | Reject; replaced by stratified group split + group CV |
| Published label thresholds | Reuse with documentation |
