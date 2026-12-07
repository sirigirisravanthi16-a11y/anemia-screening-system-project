# ML-only anemia screening from EYES-DEFY conjunctival images — FINAL (V4)

Classical image processing + handcrafted features + classical machine learning on
the [EYES-DEFY-ANEMIA](https://ieee-dataport.org/documents/eyes-defy-anemia)
dataset (DOI 10.21227/t5s2-4j73). **No deep learning anywhere**; segmentation =
dataset-provided manual ROI masks (alpha channel of the ROI PNGs).

**Research status**: complete (V1→V4 closed; see PROJECT_STATUS_FINAL.md).
This is a **research screening model** — *not* a clinically validated diagnostic
system and not ready for any clinical use.

## What it does

Screens subjects as anemic / non-anemic from a conjunctival photograph using:
WHO sex-specific Hb labels for training (Hb < 12 F / < 13 M g/dL), 324
handcrafted colour/texture/spatial features of the palpebral ROI under CLAHE,
and a HistGradientBoosting classifier at a development-OOF-selected threshold
(0.15). A research quality-control module (V4) can flag captures as low/medium/
high quality; "low" recommends recapture. It never diagnoses.

## Official results (locked 55-subject test; one-shot; seed 42)

| Metric | Value | 95% Wilson CI |
|---|---|---|
| Accuracy | **83.64% (46/55)** | [71.7, 91.1] |
| Sensitivity | 86.96% | [67.9, 95.5] |
| Specificity | 81.25% | [64.7, 91.1] |
| F1 | 81.63% | — |
| F2 | 84.75% | — |
| ROC-AUC | 92.26% | — |

Confusion matrix: TP 20, TN 26, FP 6, FN 3. ROC-AUC 92.26% is a ranking metric,
**not** accuracy. The ≥90% accuracy goal was **not achieved** and was not forced.
Development OOF (n=162): F2 0.927, accuracy 0.877, sensitivity 0.971,
specificity 0.809.

## Version history (facts, not ranking)

- **V1** — 92-feature baseline, logistic regression; test accuracy 78.18%,
  recall 1.000, specificity 0.625.
- **V2** — 324-feature staged search (13,590 configs) → HistGB; test accuracy
  83.64% (+5.5 pp), specificity 81.25% (+18.8 pp), recall 86.96% (−13.0 pp).
- **V3** — 45 quality/spatial features tested in a 288-config ablation:
  **negative result** (none beat baseline dev-OOF F2 0.927); baseline retained.
- **V4** — robustness: cross-site transfer collapses (F2 0.625 / 0.096);
  quality features predict correctness (AUC 0.755); reject-option analysis
  (accuracy among retained 87.7% → 92.3% at 79.6% coverage, dev only).
  Final model = V2/V3 configuration; QC wrapper = research tooling.

## Repository layout

```
src/        pipeline code (V1-V4 + final audits/tests/demo)
scripts/    run_demo.py (research inference demo)
data/       raw (not redistributed) / processed / splits / features
results/    all version artifacts + paper/{tables,figures}
literature/ verified reference table
*.md        audits, guides, reports (see below)
```

Key documents: `FINAL_RESEARCH_REPORT.md` (full report) · `FINAL_RESULTS.csv` ·
`FINAL_VERSION_COMPARISON.md` · `FINAL_LEAKAGE_AUDIT.md` ·
`FINAL_SECURITY_AUDIT.md` · `FINAL_DATA_INTEGRITY.md` ·
`FINAL_TEST_REPORT.md` · `DATASET_BIAS_AND_LIMITATIONS.md` ·
`V4_MODEL_DECISION.md` · `REPRODUCTION_GUIDE.md` · `paper/MANUSCRIPT.md`.

## Web inference (research demonstration)

A web demonstration of the frozen model lives in `frontend/` + `src/api/` +
`src/inference/`: upload an eye image, optionally crop the palpebral region,
and receive the frozen model's research screening result (threshold 0.15)
with quality status and disclaimers. It runs the exact training-time feature
pipeline (bit-exact vs the frozen model — golden-reference tested) and never
stores uploads.

```bash
py -m uvicorn api.main:app --app-dir src --port 8000   # then open http://127.0.0.1:8000/
py -m pytest tests/ -q                                  # 21 web/inference tests
```

Docs: `docs/WEB_INFERENCE.md`, `docs/WEB_INFERENCE_REPRODUCIBILITY.md`,
`docs/PRIVACY.md`, `docs/WEB_LIMITATIONS.md`,
`docs/WEB_INFERENCE_FINAL_REPORT.md`. The website is a research screening
demonstration, not a medical device, and does not diagnose anemia.

## Reproducibility

```bash
py -u src/v2_extract_features.py   # after obtaining the dataset (see below)
py -u src/v2_final_eval.py         # ... full order in REPRODUCTION_GUIDE.md
py scripts/run_demo.py             # research screening demo (no diagnosis)
```

Environment: `environment_final.txt` / `requirements_final.txt` (Python 3.13,
scikit-learn 1.9.0, xgboost 3.4.0). Determinism verified: fresh-process reloads
reproduce predictions/metrics exactly (FINAL_REPRODUCIBILITY.json = PASS).

## Limitations

Single small dataset (217 subjects; 55-subject test set, ±9 pp CI); site
imbalance and site-correlated acquisition differences (cross-site transfer
fails); manual masks of unvalidated quality; no external validation; QC
thresholds are development-derived only. Details:
DATASET_BIAS_AND_LIMITATIONS.md.

## Citation & license

Dataset: EYES-DEFY-ANEMIA, IEEE DataPort, DOI 10.21227/t5s2-4j73 — cite
Dimauro et al. 2023 and the dataset DOI; **raw images are not redistributed**
(see DATA_LICENSE_NOTES.md; DATA_DOWNLOAD_INSTRUCTIONS in the archive).
Pipeline code: research use; no warranty. Reference methodology: ESAM (MIT) —
see EXTERNAL_CODE_AUDIT.md.
