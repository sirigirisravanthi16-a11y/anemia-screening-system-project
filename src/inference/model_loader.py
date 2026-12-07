"""Frozen-model loading + integrity verification for the web inference service.

Loads results/final_model.joblib (the V4-final frozen pipeline = the V2/V3
configuration). No training, no fitting, no threshold changes — ever.
Fail-safe: if the artifact is missing or incompatible the service refuses to
become ready.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "results" / "final_model.joblib"
WEB_MODEL_PATH = ROOT / "results" / "web_inference" / "web_model.joblib"
WEB_META_PATH = ROOT / "results" / "web_inference" / "web_model_metadata.json"
WEB_EXPECTED_THRESHOLD = 0.5
META_PATH = ROOT / "results" / "web_inference" / "model_metadata.json"
EXPECTED_THRESHOLD = 0.15
EXPECTED_FEATURE_COUNT = 324


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle() -> dict:
    """Load the frozen bundle once and verify integrity; raise on any mismatch."""
    if not MODEL_PATH.exists():
        raise RuntimeError(f"frozen model not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    required = {"pipeline", "threshold", "feature_cols", "model_name", "params"}
    missing = required - bundle.keys()
    if missing:
        raise RuntimeError(f"model bundle missing keys: {missing}")
    if bundle["model_name"] != "HistGB":
        raise RuntimeError(f"unexpected model: {bundle['model_name']}")
    if abs(float(bundle["threshold"]) - EXPECTED_THRESHOLD) > 1e-9:
        raise RuntimeError(
            f"threshold drift: {bundle['threshold']} != {EXPECTED_THRESHOLD}")
    if len(bundle["feature_cols"]) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"feature count drift: {len(bundle['feature_cols'])} != "
            f"{EXPECTED_FEATURE_COUNT}")

    meta = {}
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text())
        model_sha = sha256_file(MODEL_PATH)
        recorded = meta.get("model_sha256")
        if recorded and recorded != model_sha:
            raise RuntimeError("model sha256 mismatch vs model_metadata.json")
    bundle["meta"] = meta
    bundle["model_sha256"] = sha256_file(MODEL_PATH)
    return bundle


class ModelService:
    """Process-wide singleton; loaded once at startup, read-only afterwards."""

    _instance: "ModelService | None" = None

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.feature_cols = list(bundle["feature_cols"])
        self.model_sha256 = bundle["model_sha256"]
        self.meta = bundle.get("meta", {})

    @classmethod
    def get(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = cls(load_bundle())
        return cls._instance


def load_web_bundle() -> dict:
    """Load the augmented web model (V5) and verify integrity."""
    if not WEB_MODEL_PATH.exists():
        raise RuntimeError(f"web model not found: {WEB_MODEL_PATH}")
    bundle = joblib.load(WEB_MODEL_PATH)
    required = {"pipeline", "threshold", "feature_cols", "model_name", "params"}
    missing = required - bundle.keys()
    if missing:
        raise RuntimeError(f"web model bundle missing keys: {missing}")
    if bundle["model_name"] != "XGBoost":
        raise RuntimeError(f"unexpected web model: {bundle['model_name']}")
    if abs(float(bundle["threshold"]) - WEB_EXPECTED_THRESHOLD) > 1e-9:
        raise RuntimeError(
            f"web threshold drift: {bundle['threshold']} != {WEB_EXPECTED_THRESHOLD}")
    if len(bundle["feature_cols"]) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"web feature count drift: {len(bundle['feature_cols'])} != "
            f"{EXPECTED_FEATURE_COUNT}")
    meta = {}
    if WEB_META_PATH.exists():
        meta = json.loads(WEB_META_PATH.read_text())
    bundle["meta"] = meta
    bundle["model_sha256"] = sha256_file(WEB_MODEL_PATH)
    return bundle


class WebService:
    """Process-wide singleton for the augmented web model."""

    _instance: "WebService | None" = None

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.feature_cols = list(bundle["feature_cols"])
        self.model_sha256 = bundle["model_sha256"]
        self.meta = bundle.get("meta", {})

    @classmethod
    def get(cls) -> "WebService":
        if cls._instance is None:
            cls._instance = cls(load_web_bundle())
        return cls._instance
