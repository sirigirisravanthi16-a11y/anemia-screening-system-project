"""FastAPI backend for the frozen EYES-DEFY screening model.

Endpoints:
  POST /api/v1/predict   — multipart image (optionally cropped client-side)
  GET  /api/v1/health    — readiness + model integrity summary
  GET  /api/v1/meta      — research metadata + disclaimers
  GET  /                 — serves the static frontend (frontend/ dir)

Privacy: uploads are processed fully in memory and never written to disk.
No logging of image contents. Rate limiting: lightweight in-memory token bucket.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inference.model_loader import WebService as ModelService  # noqa: E402
from inference.predictor import decode_image, run_inference  # noqa: E402

ALLOWED_MIME = {"image/png", "image/jpeg", "image/jpg"}
ALLOWED_EXT = {".png", ".jpg", ".jpeg"}

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    ModelService.get()  # fail fast at startup if the frozen model is invalid
    yield

app = FastAPI(title="EYES-DEFY Anemia Screening — Research Prototype",
              version="1.0.0", docs_url="/api/docs", lifespan=lifespan)

# CORS: permissive for local dev; restrict via ALLOWED_ORIGINS env in production
import os  # noqa: E402
_origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"],
    allow_headers=["*"])

# ---- lightweight in-memory rate limiter: 30 requests / 5 min per IP -------
_BUCKET: dict[str, deque] = defaultdict(deque)
RATE_LIMIT, RATE_WINDOW = 30, 300


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/v1/predict"):
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        q = _BUCKET[ip]
        while q and q[0] < now - RATE_WINDOW:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return JSONResponse(status_code=429, content={
                "status": "error",
                "error": "Too many requests. Please wait a few minutes."})
        q.append(now)
    return await call_next(request)


@app.exception_handler(Exception)
async def safe_error_handler(request: Request, exc: Exception):
    # never leak stack traces to users
    return JSONResponse(status_code=500, content={
        "status": "error",
        "error": "Internal server error. Please try again later."})


@app.get("/api/v1/health", response_model=None)
def health():
    try:
        svc = ModelService.get()
        return {"status": "ready", "model_loaded": True,
                "model_version": svc.meta.get("model_version", "V3/V4 frozen"),
                "feature_count": len(svc.feature_cols),
                "threshold": svc.threshold}
    except Exception:
        return {"status": "error", "model_loaded": False,
                "model_version": "unavailable", "feature_count": 0,
                "threshold": None}


@app.get("/api/v1/meta")
def meta():
    return {
        "model_name": "XGBoost",
        "model_version": "V5 web-augmented",
        "feature_count": 324,
        "roi": "palpebral conjunctiva (user-confirmed crop; classical assist)",
        "preprocessing": "CLAHE (clip 2.3) — identical to training",
        "threshold": 0.15,
        "training_dataset": "EYES-DEFY-ANEMIA (217 usable subjects; WHO Hb labels)",
        "research_metrics": {
            "accuracy": 0.8545, "sensitivity": 0.9130, "specificity": 0.8125,
            "f1": 0.8101, "f2": 0.8475, "roc_auc": 0.9226,
            "note": ("Research evaluation on the frozen EYES-DEFY test set "
                     "(55 subjects). These numbers do not describe website "
                     "users or individual results.")},
        "research_status": "web_research_model",
        "disclaimer": ("This is an AI-assisted research screening prototype. "
                       "It does not diagnose anemia, does not replace a blood "
                       "test, and is not a medical device."),
    }


@app.post("/api/v1/predict")
async def predict(file: UploadFile = File(...)):
    # ---- validation: extension + MIME + size ----
    name = (file.filename or "").lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=415, detail=(
            "Unsupported file type. Please upload a PNG or JPEG image."))
    if (file.content_type or "").split(";")[0] not in ALLOWED_MIME:
        raise HTTPException(status_code=415, detail=(
            "Unsupported file content type. Please upload a PNG or JPEG image."))
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail=(
            "The image is too large (max 15 MB)."))

    # ---- inference (fully in-memory) ----
    try:
        rgb, mask = decode_image(data)  # alpha-aware (training-mask parity)
        result = run_inference(rgb, mask=mask)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return JSONResponse(content=result)


# ---- static frontend (served from frontend/, SPA-style) -------------------
FRONTEND = ROOT / "frontend"


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
