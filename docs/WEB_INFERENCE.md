# Web Inference System — Documentation

The web system is an **inference demonstration of the frozen research model**.
It is not a new validation dataset, not a diagnostic system, and not a medical
device. No website-user results are included in the research paper.

## Architecture

```
Browser (frontend/index.html — no build step, vanilla JS)
   │  user uploads eye image; optional on-canvas ROI crop (Option A)
   │  optional classical ROI hint available server-side (Option B)
   ▼
FastAPI backend (src/api/main.py)  —  uvicorn api.main:app --app-dir src
   │  validation: extension, MIME, size ≤ 15 MB, pixel cap ≤ 40 MP
   │  decode_image(): alpha-aware decode (training-mask parity)
   ▼
Frozen inference package (src/inference/)
   │  roi.py         validation gates (min pixels, shape) — never crops
   │  features.py    EXACT training order: clahe23 on FULL image →
   │                 bbox crop (margin 1) → LBP → extract_cropped → 324 feats
   │  quality.py     V4-derived research QC status + warnings (never silent)
   │  model_loader.py loads results/final_model.joblib once; verifies
   │                 sha256 vs model_metadata.json; fails fast on drift
   ▼
Frozen HistGradientBoosting (StandardScaler → HistGB) + threshold 0.15
   ▼
JSON screening result (score, quality, explanation, disclaimer)
```

## Frozen model (immutable)

- Artifact: `results/final_model.joblib` (sha256 `2d4153aa9c8342a4…`)
- Model: `HistGradientBoostingClassifier` (lr 0.1, max_depth None,
  min_samples_leaf 15, seed 42) behind a `StandardScaler`
- Features: 324 handcrafted (palpebral / full mask / clahe23)
- Threshold: **0.15** (frozen; never adjusted per request)
- Metadata: `results/web_inference/model_metadata.json`
  (`model_status: frozen_research_model`)

## Feature-parity guarantee

The web pipeline calls the *training* functions themselves
(`v2_extract_features.apply_preprocess`, `lbp_hist_for`, `extract_cropped`)
in the identical `build_combo` order. The golden-reference test
(`src/make_golden_reference.py`) recomputes training features live for 12
deterministic development subjects and requires **exact float64 equality**
with the web path plus identical model scores:
`results/web_inference/inference_validation.json` — **PASS 12/12**.

Automated tests: `py -m pytest tests/ -q` (21 tests).

## Privacy

Uploads are decoded in memory and never written to disk. No image logging, no
third-party services, no training on user images. See `PRIVACY.md`.

## Security

`src/web_security_audit.py` → `results/web_inference/web_security_audit.json`
(**PASS**: 11/11 web checks + static repo scan). Controls: extension/MIME
validation, 15 MB cap, 40 MP decompression cap, safe filenames (never used in
paths), rate limiting (30 req / 5 min per IP), CORS via `ALLOWED_ORIGINS` env
in production, generic error messages (no stack traces).

## Local run

```bash
py -m uvicorn api.main:app --app-dir src --port 8000
# open http://127.0.0.1:8000/  (API docs: /api/docs)
```

Deployment: serve the frontend statically and run the FastAPI backend
server-side; the model never ships to the browser. Restrict `ALLOWED_ORIGINS`
and run behind TLS in production.
