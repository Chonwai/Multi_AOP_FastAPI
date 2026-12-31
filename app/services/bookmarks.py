"""Bookmark persistence scoped by authenticated user (T04)."""

from __future__ import annotations

import uuid
from typing import List

from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import Bookmark
from app.models.history import BookmarkCreate, BookmarkListResponse, BookmarkOut
from app.services.history import _iso_z, _persistence_unavailable
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


def _to_model(bookmark: Bookmark) -> BookmarkOut:
    return BookmarkOut(
        id=str(bookmark.id),
        sequence=bookmark.sequence,
        note=bookmark.note,
        wet_lab_label=bookmark.wet_lab_label,
        created_at=_iso_z(bookmark.created_at),
    )


def create_bookmark(
    session: Session, *, user_id: uuid.UUID, payload: BookmarkCreate
) -> BookmarkOut:
    bookmark = Bookmark(
        user_id=user_id,
        sequence=payload.sequence,
        note=payload.note,
        wet_lab_label=payload.wet_lab_label,
    )
    try:
        session.add(bookmark)
        session.commit()
        session.refresh(bookmark)
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Bookmark already exists",
        )
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("create_bookmark", exc)
    return _to_model(bookmark)


def list_bookmarks(
    session: Session, *, user_id: uuid.UUID
) -> BookmarkListResponse:
    stmt = (
        select(Bookmark)
        .where(Bookmark.user_id == user_id)
        .order_by(Bookmark.created_at.desc(), Bookmark.id.desc())
    )
    try:
        rows: List[Bookmark] = list(session.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("list_bookmarks", exc)
    items = [_to_model(row) for row in rows]
    return BookmarkListResponse(items=items, total=len(items))


def delete_bookmark(
    session: Session, *, user_id: uuid.UUID, sequence: str
) -> None:
    try:
        result = session.execute(
            delete(Bookmark).where(
                Bookmark.user_id == user_id, Bookmark.sequence == sequence
            )
        )
        if result.rowcount == 0:
            session.rollback()
            raise HTTPException(status_code=404, detail="Bookmark not found")
        session.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("delete_bookmark", exc)
