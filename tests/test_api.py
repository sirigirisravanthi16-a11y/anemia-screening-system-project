"""API tests: real predictions through FastAPI TestClient + error states."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _dev_png_bytes():
    import cv2
    import numpy as np
    import pandas as pd

    from v2_extract_features import load_roi

    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    dev = set(pd.read_csv(
        ROOT / "data" / "processed" / "splits" / "dev_split.csv")["patient_id"])
    rel = meta[meta.patient_id.isin(dev)]["roi_path_palpebral"].iloc[0]
    rgb, mask = load_roi(ROOT / "data" / "raw" / rel)
    bgra = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                      (mask * 255).astype(np.uint8)])
    ok, buf = cv2.imencode(".png", bgra)
    assert ok
    return buf.tobytes()


def test_health_ready(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ready"
    assert j["model_loaded"] is True
    assert j["feature_count"] == 324
    assert j["threshold"] == 0.5


def test_meta_reports_research_metrics(client):
    r = client.get("/api/v1/meta")
    assert r.status_code == 200
    j = r.json()
    assert j["research_status"] == "web_research_model"
    m = j["research_metrics"]
    assert abs(m["accuracy"] - 0.8545) < 1e-3
    assert abs(m["roc_auc"] - 0.9226) < 1e-6
    assert "not" in m["note"].lower() or "do not" in m["note"].lower()


def test_predict_real_image_invokes_model(client):
    """Proves the API actually runs the frozen model on the uploaded image."""
    from inference.model_loader import ModelService
    import io

    data = _dev_png_bytes()
    r = client.post("/api/v1/predict",
                    files={"file": ("roi.png", io.BytesIO(data), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "screening_result"
    assert j["prediction"] in ("anemia_screening_positive",
                               "anemia_screening_negative")
    assert j["threshold"] == 0.5
    assert j["model"]["feature_count"] == 324

    # identical input must give the identical score (deterministic model path)
    r2 = client.post("/api/v1/predict",
                     files={"file": ("roi.png", io.BytesIO(data), "image/png")})
    assert r2.json()["probability"] == j["probability"]

    # and must equal direct pipeline inference on the same bytes
    from inference.predictor import decode_image, run_inference
    rgb, mask = decode_image(data)
    direct = run_inference(rgb, mask)
    assert direct["probability"] == j["probability"]


def test_predict_rejects_invalid_file(client):
    import io

    r = client.post("/api/v1/predict",
                    files={"file": ("x.txt", io.BytesIO(b"hello world" * 100),
                                    "text/plain")})
    assert r.status_code == 415


def test_predict_rejects_corrupt_image(client):
    import io

    r = client.post("/api/v1/predict",
                    files={"file": ("fake.png", io.BytesIO(b"\x00" * 5000),
                                    "image/png")})
    assert r.status_code == 422
    assert "error" not in r.json() or "detail" in r.json()
    body = r.json()
    assert "detail" in body and isinstance(body["detail"], str)


def test_predict_never_leaks_stack_traces(client, monkeypatch):
    import io

    import api.main as api_main

    def boom(*a, **k):
        raise RuntimeError("SECRET INTERNAL PATH /home/me/model.pkl")
    monkeypatch.setattr(api_main, "run_inference", boom)
    # A TestClient with raise_server_exceptions=False lets the app's exception
    # handler produce the response instead of re-raising inside the client.
    from fastapi.testclient import TestClient
    tc = TestClient(client.app, raise_server_exceptions=False)
    r = tc.post("/api/v1/predict",
                files={"file": ("roi.png", io.BytesIO(_dev_png_bytes()),
                               "image/png")})
    assert r.status_code == 500
    assert "SECRET" not in r.text
    assert "model.pkl" not in r.text
    assert "stack" not in r.text.lower()


def test_static_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "AI-Assisted Anemia Screening" in r.text
