# DATA_LICENSE_NOTES.md — Dataset license / usage terms

Date: 2026-09-22 · Dataset: **EYES-DEFY-ANEMIA** (IEEE DataPort,
DOI 10.21227/t5s2-4j73, https://ieee-dataport.org/documents/eyes-defy-anemia).

## What the terms say (as verified from the IEEE DataPort documentation page)

- Access: IEEE DataPort datasets are provided under the IEEE DataPort Terms of
  Use; this dataset's page does not grant open redistribution rights. Access
  requires an IEEE DataPort account; the license is **not** a permissive
  open-data license.
- Citation: users are expected to cite the dataset (DOI above) and the
  originating publication (Dimauro et al. 2023).
- Redistribution: the terms do not permit re-hosting the raw dataset; derived
  aggregates/results are consistent with normal scholarly use.

## Consequences for this repository

| Item | Decision |
|---|---|
| Raw images (`data/raw/dataset anemia/**`) | **NOT included** in the final archive or Git history; users must obtain the dataset themselves |
| `data/processed/metadata.csv` (Hb-derived labels) | kept internal; archive contains only split **ID lists** (pseudonymous `india_NNN`/`italy_NNN`) needed to reproduce the split |
| Feature CSVs (`data/features/*.csv`) | kept internal (derived from the images); not required for understanding the reports |
| Derived statistics in reports/paper | publishable (aggregate research results) |
| Error CSVs | contain only pseudonymous IDs + image-derived statistics; publishable |

## Required citation block

> Dimauro G., Caivano D., Girardi F. "An intelligent non-invasive system for
> automated diagnosis of anemia exploiting a novel dataset." (2023).
> Dataset: EYES-DEFY-ANEMIA, IEEE DataPort, DOI 10.21227/t5s2-4j73.

## How to obtain the data (DATA_DOWNLOAD_INSTRUCTIONS)

1. Create/sign in to an IEEE DataPort account.
2. Open https://ieee-dataport.org/documents/eyes-defy-anemia and accept the terms.
3. Download the dataset archive and extract to `data/raw/dataset anemia/`
   (folder layout: `India/<Number>/*.png|jpg`, `Italy/<Number>/...`).
4. Run the reproduction pipeline (REPRODUCTION_GUIDE.md) — `build_metadata.py`
   regenerates metadata/labels/splits deterministically (seed 42).

## Note on the external reference code

`ESAM-main.zip` (MIT) is kept out of the redistributable archive as well; see
EXTERNAL_CODE_AUDIT.md.
