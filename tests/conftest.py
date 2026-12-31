"""Shared pytest configuration for the T04 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api.rate_limit import reset_rate_limiter
from app.auth.jwt import reset_jwt_verifier
from app.db.session import reset_engine_cache


@pytest.fixture(autouse=True)
def _reset_process_caches():
    """Isolate in-process limiter, JWKS verifier and engine caches per test."""
    reset_rate_limiter()
    reset_jwt_verifier()
    reset_engine_cache()
    yield
    reset_rate_limiter()
    reset_jwt_verifier()
    reset_engine_cache()
