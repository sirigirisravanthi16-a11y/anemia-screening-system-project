# EXTERNAL_CODE_AUDIT.md — External repositories: reference vs copied code

Date: 2026-09-22 · Audit of all external repositories referenced by the project.
Verdict up front: **no external code was copied into this project**; one
repository (ESAM) was inspected for methodology only.

## 1. ESAM — https://github.com/SunilkumarAdapa/ESAM

- **License**: MIT (as stated in the repository at audit time).
- **Status in workspace**: `ESAM-main.zip` present; extracted read-only for
  inspection; **none of its code is imported, vendored, or executed** by this
  project.
- **What was inspected** (`Gradio_app/Feature_extraction.py`, RF model, notebooks):
  feature ideas (CLAHE on L, High-Hue-Ratio, gray entropy/brightness, 3×3 grid
  stats) and its split/protocol (flat random split — rejected).
- **What was reused**: three feature *concepts* (CLAHE preprocessing, High-Hue
  Ratio, gray entropy), independently implemented in `src/extract_features.py`
  / `src/v2_extract_features.py` with different code, extended statistics, and a
  different evaluation protocol. Attribution: methodology reference in reports;
  MIT license permits this use with the license text retained in the archive
  (see `archive (4).zip` handling note in DATA_LICENSE_NOTES.md — ESAM-main.zip
  is kept out of the redistributable archive).
- **What was NOT reused**: its MedSAM/DeepLab segmentation (deep learning —
  excluded by project scope), its notebooks, its split, its results.

## 2. Anemia-Detection-using-conjunctiva-images —
https://github.com/shivombansal/Anemia-Detection-using-conjunctiva-images

- **Status**: referenced for literature verification only (not present in the
  workspace at any point; nothing inspected at code level beyond its public
  README during the V4 literature pass). **No code reused.**

## 3. AnemiaFeatureSelect — https://github.com/arpitadash/AnemiaFeatureSelect

- **Status**: referenced for literature verification only (not present in the
  workspace). **No code reused.**

## 4. Attribution requirements

- ESAM: MIT license text must accompany any redistribution of the archive that
  includes `ESAM-main.zip`; the final archive **excludes** it (our archive ships
  only our own code; ESAM is cited by URL in the reports).
- Datasets: see DATA_LICENSE_NOTES.md (EYES-DEFY-ANEMIA is licensed via IEEE
  DataPort; raw images are not redistributed).

## 5. Originality statement

All pipeline code in `src/` and `scripts/` was written for this project. Where a
feature or preprocessing idea traces to external work, it is cited above and in
`FEATURE_DICTIONARY.md` / `V3_FEATURE_DICTIONARY.md`. No claim of independent
originality is made for the underlying feature *concepts*.
