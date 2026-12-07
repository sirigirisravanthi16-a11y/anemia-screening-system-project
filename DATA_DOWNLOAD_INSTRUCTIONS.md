# DATA_DOWNLOAD_INSTRUCTIONS.md

The EYES-DEFY-ANEMIA dataset is **not redistributed** with this project (IEEE
DataPort terms; see DATA_LICENSE_NOTES.md). To run the pipeline:

1. Create a free IEEE DataPort account and open
   <https://ieee-dataport.org/documents/eyes-defy-anemia> (DOI 10.21227/t5s2-4j73).
2. Accept the terms and download the dataset archive.
3. Extract so the layout is:

```
data/raw/dataset anemia/
├── India/
│   ├── India.xlsx
│   └── <Number>/ ...jpg + ROI PNGs
└── Italy/
    ├── Italy.xlsx
    └── <Number>/ ...
```

4. Install dependencies: `py -m pip install -r requirements_final.txt`
5. Follow REPRODUCTION_GUIDE.md from step 1 (`py src/build_metadata.py`).

Expected counts after step 1: 218 metadata rows (217 usable after dropping
italy_093, no Hb); splits 162 dev / 55 test (seed 42). The frozen split ID lists
are shipped in `data/processed/splits/` so your split will match ours exactly.
