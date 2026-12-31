"""Declarative base for SQLAlchemy 2.0 models."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base; schema is owned by Alembic migrations."""
