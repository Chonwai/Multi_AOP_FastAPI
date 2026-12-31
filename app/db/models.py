"""SQLAlchemy 2.0 models for the v2.0 history schema.

The Alembic migration (alembic/versions/0001_t04_history.py) is the source of
truth for constraints and indexes; these models mirror it for ORM queries.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Double,
    ForeignKeyConstraint,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class PredictionRun(Base):
    """One persisted prediction run owned by a Supabase user."""

    __tablename__ = "prediction_runs"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "client_claim_id",
            name="uq_prediction_runs_user_client_claim_id",
        ),
        CheckConstraint(
            "origin IN ('server_verified','client_claimed')",
            name="ck_prediction_runs_origin",
        ),
        CheckConstraint(
            "mode IN ('single','batch','sliding_window')",
            name="ck_prediction_runs_mode",
        ),
        CheckConstraint(
            "status IN ('queued','running','completed','failed')",
            name="ck_prediction_runs_status",
        ),
        CheckConstraint("input_count >= 0", name="ck_prediction_runs_input_count"),
        CheckConstraint("aop_count >= 0", name="ck_prediction_runs_aop_count"),
        CheckConstraint(
            "threshold >= 0 AND threshold <= 1",
            name="ck_prediction_runs_threshold",
        ),
        Index(
            "ix_prediction_runs_user_created_at",
            "user_id",
            text("created_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    client_claim_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    origin: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'single'")
    )
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'completed'")
    )
    input_count: Mapped[int] = mapped_column(Integer, nullable=False)
    aop_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    threshold: Mapped[float] = mapped_column(
        Double, nullable=False, server_default=text("0.5")
    )
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    model_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    processing_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now()
    )

    items: Mapped[List["PredictionItem"]] = relationship(
        "PredictionItem",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PredictionItem.seq_index",
    )


class PredictionItem(Base):
    """One sequence-level result belonging to a prediction run."""

    __tablename__ = "prediction_items"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id"],
            ["prediction_runs.id"],
            name="fk_prediction_items_run_id_prediction_runs",
            ondelete="CASCADE",
        ),
        UniqueConstraint("run_id", "seq_index", name="uq_prediction_items_run_seq"),
        CheckConstraint("seq_index >= 0", name="ck_prediction_items_seq_index"),
        CheckConstraint("length >= 1", name="ck_prediction_items_length"),
        CheckConstraint(
            "probability >= 0 AND probability <= 1",
            name="ck_prediction_items_probability",
        ),
        CheckConstraint("prediction IN (0,1)", name="ck_prediction_items_prediction"),
        CheckConstraint(
            "confidence IN ('low','medium','high')",
            name="ck_prediction_items_confidence",
        ),
        Index(
            "ix_prediction_items_run_aop_prob",
            "run_id",
            "is_aop",
            text("probability DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    seq_index: Mapped[int] = mapped_column(Integer, nullable=False)
    sequence: Mapped[str] = mapped_column(Text, nullable=False)
    length: Mapped[int] = mapped_column(Integer, nullable=False)
    probability: Mapped[float] = mapped_column(Double, nullable=False)
    prediction: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    is_aop: Mapped[bool] = mapped_column(Boolean, nullable=False)
    confidence: Mapped[str] = mapped_column(Text, nullable=False)
    is_out_of_domain: Mapped[bool] = mapped_column(Boolean, nullable=False)
    known_dataset_hit: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    descriptors: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now()
    )

    run: Mapped["PredictionRun"] = relationship(
        "PredictionRun", back_populates="items"
    )


class Bookmark(Base):
    """A user's bookmarked sequence with an optional wet-lab label."""

    __tablename__ = "bookmarks"
    __table_args__ = (
        UniqueConstraint("user_id", "sequence", name="uq_bookmarks_user_sequence"),
        CheckConstraint(
            "wet_lab_label IS NULL OR wet_lab_label IN "
            "('confirmed_aop','confirmed_non_aop','unknown')",
            name="ck_bookmarks_wet_lab_label",
        ),
        Index(
            "ix_bookmarks_user_created_at",
            "user_id",
            text("created_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    sequence: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    wet_lab_label: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now()
    )
