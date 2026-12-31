"""Lazy SQLAlchemy engine/session management for persisted history.

No connection is created at import time; engines are cached per normalized URL
so tests can monkeypatch ``settings.DATABASE_URL`` and reset the cache.
"""

from __future__ import annotations

import threading
from typing import Dict, Generator, Optional

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

_engines: Dict[str, Engine] = {}
_engine_lock = threading.Lock()


def normalize_database_url(raw: str) -> str:
    """Map plain Postgres URLs to the psycopg v3 driver without logging them."""
    url = raw.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def database_configured() -> bool:
    """True when a non-empty DATABASE_URL is configured (read per call)."""
    value = getattr(settings, "DATABASE_URL", None)
    return bool(value and str(value).strip())


def get_engine(url: Optional[str] = None) -> Engine:
    """Return a cached engine for the URL; raises if no URL is configured."""
    raw = url or getattr(settings, "DATABASE_URL", None)
    if not raw or not str(raw).strip():
        raise RuntimeError("DATABASE_URL is not configured")
    normalized = normalize_database_url(str(raw))
    engine = _engines.get(normalized)
    if engine is None:
        with _engine_lock:
            engine = _engines.get(normalized)
            if engine is None:
                engine = create_engine(
                    normalized,
                    pool_pre_ping=True,
                    pool_size=5,
                    max_overflow=10,
                    future=True,
                )
                _engines[normalized] = engine
    return engine


def dispose_engines() -> None:
    """Dispose and forget every cached engine."""
    with _engine_lock:
        engines = list(_engines.values())
        _engines.clear()
    for engine in engines:
        engine.dispose()


def reset_engine_cache() -> None:
    """Test helper: drop cached engines so a new DATABASE_URL takes effect."""
    dispose_engines()


def _new_session() -> Session:
    factory = sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
        future=True,
    )
    return factory()


def get_db() -> Generator[Session, None, None]:
    """Required DB session dependency; 503 when persistence is not configured."""
    if not database_configured():
        raise HTTPException(status_code=503, detail="Database is not configured")
    session = _new_session()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_optional_db() -> Generator[Optional[Session], None, None]:
    """Optional DB session for guest-capable endpoints; yields None if unset."""
    if not database_configured():
        yield None
        return
    session = _new_session()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
