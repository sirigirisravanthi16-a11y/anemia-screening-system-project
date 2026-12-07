"""Shared pytest fixtures for the web-inference test suite (session-scoped)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from inference.model_loader import load_bundle  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def model():
    return load_bundle()["pipeline"]


@pytest.fixture(scope="session")
def dev_image_bytes():
    """A real development-cohort palpebral image as raw PNG bytes."""
    d = ROOT / "data" / "raw" / "palpebral"
    for p in sorted(d.glob("*.png")):
        return p.read_bytes()
    pytest.skip("no development images available on disk")
