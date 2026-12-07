"""Pydantic schemas for the inference API (documented response shape)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class QualityBlock(BaseModel):
    status: str
    score: float
    checks: list[dict[str, Any]]
    warnings: list[str]


class ModelBlock(BaseModel):
    name: str
    feature_count: int
    version: str
    sha256: str


class ScreeningResponse(BaseModel):
    status: str
    prediction: str
    headline: str
    probability: float
    probability_note: str
    threshold: float
    quality: QualityBlock
    model: ModelBlock
    explanation: str
    disclaimer: str


class ErrorResponse(BaseModel):
    status: str = "error"
    error: str
    detail: str = ""


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    feature_count: int
    threshold: float


class MetaResponse(BaseModel):
    model_name: str
    model_version: str
    feature_count: int
    roi: str
    preprocessing: str
    threshold: float
    training_dataset: str
    research_metrics: dict[str, float]
    research_status: str
    disclaimer: str
