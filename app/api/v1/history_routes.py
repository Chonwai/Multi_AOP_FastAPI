"""Authenticated history, claim and bookmark endpoints (T04)."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.rate_limit import rate_limit_required
from app.auth.dependencies import RequiredUserDep
from app.db.session import get_db
from app.models.history import (
    BookmarkCreate,
    BookmarkListResponse,
    BookmarkOut,
    ClaimRequest,
    ClaimResponse,
    HistoryListResponse,
    HistoryUpdateRequest,
    RunDetail,
)
from app.services import bookmarks as bookmark_service
from app.services import history as history_service
from app.utils import validators

# Mounted under the parent v1 router (which owns the /api/v1 prefix).
history_router = APIRouter(tags=["history"])


@history_router.get(
    "/history",
    response_model=HistoryListResponse,
    summary="List the current user's prediction runs",
)
def list_history(
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: Optional[str] = Query(default=None),
    mode: Optional[Literal["single", "batch", "sliding_window"]] = Query(
        default=None
    ),
    q: Optional[str] = Query(default=None, max_length=100),
) -> HistoryListResponse:
    return history_service.list_runs(
        db,
        user_id=user.id,
        limit=limit,
        cursor=cursor,
        mode=mode,
        q=q,
    )


@history_router.post(
    "/history/claim",
    response_model=ClaimResponse,
    summary="Idempotently import guest runs as client-claimed history",
)
def claim_history(
    payload: ClaimRequest,
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> ClaimResponse:
    return history_service.persist_claim_runs(
        db, user_id=user.id, claim=payload
    )


@history_router.get(
    "/history/{run_id}",
    response_model=RunDetail,
    summary="Get one run with its items",
)
def get_history_run(
    run_id: str,
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> RunDetail:
    return history_service.get_run_detail(db, user_id=user.id, run_id=run_id)


@history_router.patch(
    "/history/{run_id}",
    response_model=RunDetail,
    summary="Update one run's title",
)
def patch_history_run(
    run_id: str,
    payload: HistoryUpdateRequest,
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> RunDetail:
    return history_service.update_run_title(
        db, user_id=user.id, run_id=run_id, title=payload.title
    )


@history_router.delete(
    "/history/{run_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one run and its items",
)
def delete_history_run(
    run_id: str,
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> Response:
    history_service.delete_run(db, user_id=user.id, run_id=run_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@history_router.post(
    "/bookmarks",
    response_model=BookmarkOut,
    status_code=status.HTTP_201_CREATED,
    summary="Bookmark a sequence",
)
def create_bookmark(
    payload: BookmarkCreate,
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> BookmarkOut:
    return bookmark_service.create_bookmark(
        db, user_id=user.id, payload=payload
    )


@history_router.get(
    "/bookmarks",
    response_model=BookmarkListResponse,
    summary="List the current user's bookmarks",
)
def list_bookmarks(
    user: RequiredUserDep,
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> BookmarkListResponse:
    return bookmark_service.list_bookmarks(db, user_id=user.id)


@history_router.delete(
    "/bookmarks",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one of the current user's bookmarks by sequence",
)
def delete_bookmark(
    user: RequiredUserDep,
    sequence: str = Query(..., min_length=1),
    _rate_limit=Depends(rate_limit_required),
    db: Session = Depends(get_db),
) -> Response:
    is_valid, error, normalized = validators.validate_sequence(
        sequence, max_length=200
    )
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error
        )
    bookmark_service.delete_bookmark(
        db, user_id=user.id, sequence=normalized
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
