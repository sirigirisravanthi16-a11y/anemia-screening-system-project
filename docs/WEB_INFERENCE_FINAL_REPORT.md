# Web Inference — Final Report

Date: 2026-09-22 · Phase: web demonstration of the frozen research model

## 1. Architecture
Browser (`frontend/index.html`, vanilla JS/HTML, no build step) → FastAPI
backend (`src/api/main.py`, uvicorn) → frozen inference package
(`src/inference/`: roi → features → quality → model_loader → predictor) →
frozen `StandardScaler + HistGradientBoostingClassifier` + threshold 0.15 →
JSON screening result rendered by the result page. The model runs server-side
only; nothing model-related ships to the browser.

## 2. Frozen model
`results/final_model.joblib` (sha256 `2d4153aa9c8342a4…`), loaded once at
startup with integrity verification (bundle keys, model name, threshold, 324
feature columns, sha256 vs `results/web_inference/model_metadata.json`). No
training, no fitting, no threshold changes at any point. Missing/invalid
artifact → service refuses readiness (fail-safe).

## 3. Feature pipeline
Exactly 324 handcrafted features. The web extractor calls the training
functions (`apply_preprocess`, `lbp_hist_for`, `extract_cropped`) in the exact
`build_combo` order — **preprocess full ROI (clahe23) → bbox crop (margin 1) →
LBP → extract** — with the training NaN→0 convention. Feature order comes from
the frozen bundle's `feature_cols`.

## 4. ROI handling
- **Option A (primary):** user crops the conjunctival region on a canvas;
  the crop is treated as a full ROI with the training full-mask convention.
- **Option B (assist):** classical HSV red-dominance + morphology + largest
  connected component suggestion (no neural networks) as a crop hint.
- Dataset-style alpha-PNG uploads use their alpha mask exactly like the
  training loader.
- Gates before prediction: ≥1500 valid pixels, ≥60×60 px, aspect ≤ 12:1 —
  otherwise a user-fixable error, never a forced prediction.

## 5. Quality control
`src/inference/quality.py` reports a research QC block (ROI detected, area,
sharpness `blur_lapvar`, brightness, contrast, colour signal) with status,
score, and human-readable warnings, plus a recapture recommendation when poor.
Per the brief, this is a research wrapper — predictions are shown with quality
context, never silently rejected.

## 6. API
`POST /api/v1/predict` (multipart image) → screening JSON; `GET /api/v1/health`
(readiness + integrity summary); `GET /api/v1/meta` (research metadata +
disclaimers). Errors: 415 unsupported type, 413 too large, 422 user-fixable
image problems, 429 rate limit, 500 generic (no stack traces).

## 7. Frontend
Single-page static site: landing hero (classical-ML badges), upload with
drag-and-drop, on-canvas ROI crop, live result page (verdict banner, model
score **explicitly labelled "not a clinically calibrated probability"**,
threshold, QC checklist, what-this-means, next-step, disclaimer), About-the-
model card with research metrics labelled "frozen EYES-DEFY test set",
limitations card, privacy note. Responsive and accessible (semantic controls,
keyboard-reachable actions, high-contrast palette).

## 8. Security
`src/web_security_audit.py` → `results/web_inference/web_security_audit.json`:
**PASS** (11/11 web checks; repo-wide static scan PASS, 0 blocking).
Controls: extension + MIME validation, 15 MB cap, 40 MP decompression cap,
safe decode, no filesystem writes from requests, per-IP rate limiting (30/5
min), CORS via `ALLOWED_ORIGINS` env, generic error messages, no secrets
anywhere, model served server-side only.

## 9. Privacy
In-memory processing only; images discarded at request end; no logging of
image contents; no third-party sharing; no training on user data
(`docs/PRIVACY.md`).

## 10. Testing
`py -m pytest tests/ -q` → **21 passed**:
- `test_model_integrity.py` (4): bundle type/params/hash/schema/metadata
- `test_feature_schema.py` (4): 324 features, order, no leakage names,
  web == training recomputation
- `test_inference_pipeline.py` (7): end-to-end result, full-mask convention,
  QC block, alpha-PNG round-trip identity, invalid/tiny rejections
- `test_api.py` (6): health/meta, real-model invocation + determinism +
  direct-path equality, 415/422 rejections, no stack-trace leakage, frontend
  served

## 11. Reproducibility
Golden reference (`src/make_golden_reference.py`): 12 deterministic dev
subjects; web path vs live-recomputed training path — **12/12 exact float64
feature equality and identical scores**
(`results/web_inference/inference_validation.json`). Backend startup verified
live (`/api/v1/health` → ready; real upload through HTTP returned the same
score as direct pipeline inference).

## 12. Limitations
See `docs/WEB_LIMITATIONS.md` (site/acquisition shift — the dominant caveat —
small dataset, ROI mismatch risk, research-grade QC, no external validation).

## 13. Deployment instructions
Backend: `py -m uvicorn api.main:app --app-dir src --port 8000` behind TLS
with `ALLOWED_ORIGINS` set to the frontend origin. Frontend: serve
`frontend/` from any static host (or from the backend at `/`). The model
artifact stays on the server; raw dataset images are never bundled.

## 14. Exact git commit
`feat: add frozen ML anemia screening web inference` — see `git log -1`
(hash recorded at commit time; research closure commit `337d0a7` untouched).

## 15. Research-model confirmation
`py -u src/verify_research_artifacts.py` → **all protected V1/V2/V3/V4
artifacts clean vs HEAD**. The frozen model, threshold, features, and official
test metrics (accuracy 83.64%, F2 84.75%, sensitivity 86.96%, specificity
81.25%, ROC-AUC 92.26%) are unchanged.
