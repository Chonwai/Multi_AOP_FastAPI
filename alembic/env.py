"""Alembic environment.

Reads DATABASE_URL from the process environment (falling back to
app.config.settings) and connects with a NullPool engine so migrations run
against whatever URL is supplied, including test databases.
"""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from app.config import settings
from app.db import models as _models  # noqa: F401  (register ORM tables)
from app.db.base import Base
from app.db.session import normalize_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    raw = os.environ.get("DATABASE_URL") or getattr(settings, "DATABASE_URL", None)
    if not raw or not str(raw).strip():
        raise RuntimeError(
            "DATABASE_URL is not configured; set it before running Alembic"
        )
    return normalize_database_url(str(raw))


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(
        _database_url(), poolclass=pool.NullPool, future=True
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
