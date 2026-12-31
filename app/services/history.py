"""Persistence services for prediction history, claims and bookmarks (T04).

Every read/update/delete is scoped by ``user_id`` (application layer) in
addition to the optional Postgres RLS policies. Database errors are rolled
back and mapped to a generic 503 without leaking driver details.
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import and_, delete, insert, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.db.models import PredictionItem, PredictionRun
from app.models.history import (
    ClaimRequest,
    ClaimResponse,
    ClaimRunResult,
    HistoryListResponse,
    RunDetail,
    RunItem,
    RunSummary,
)
from app.services.descriptors import descriptor_metrics, get_descriptor_service
from app.services.known_dataset import get_known_dataset_hit_index
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


def _persistence_unavailable(operation: str, exc: Exception) -> HTTPException:
    """Log only the failure class; never echo driver messages to clients."""
    logger.error(
        "Persistence failure during %s: %s", operation, type(exc).__name__
    )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Persistence temporarily unavailable",
    )


def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_input_hash(sequences: Iterable[str]) -> str:
    """SHA-256 of the sorted, normalized sequence list joined by newlines."""
    normalized = sorted(str(seq).strip().upper() for seq in sequences)
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _run_to_summary(run: PredictionRun) -> RunSummary:
    return RunSummary(
        id=str(run.id),
        client_claim_id=run.client_claim_id,
        title=run.title,
        mode=run.mode,
        status=run.status,
        origin=run.origin,
        input_count=run.input_count,
        aop_count=run.aop_count,
        threshold=float(run.threshold),
        model_version=run.model_version,
        model_sha256=run.model_sha256,
        input_hash=run.input_hash,
        processing_ms=run.processing_ms,
        error_message=run.error_message,
        created_at=_iso_z(run.created_at),
    )


def _item_to_model(item: PredictionItem) -> RunItem:
    return RunItem(
        id=str(item.id),
        seq_index=item.seq_index,
        sequence=item.sequence,
        length=item.length,
        probability=float(item.probability),
        prediction=int(item.prediction),
        is_aop=bool(item.is_aop),
        confidence=item.confidence,
        is_out_of_domain=bool(item.is_out_of_domain),
        known_dataset_hit=item.known_dataset_hit,
        descriptors=item.descriptors,
        created_at=_iso_z(item.created_at),
    )


def _run_to_detail(run: PredictionRun) -> RunDetail:
    ordered_items = sorted(run.items, key=lambda item: item.seq_index)
    return RunDetail(
        **_run_to_summary(run).model_dump(),
        items=[_item_to_model(item) for item in ordered_items],
    )


def _parse_run_uuid(run_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(run_id))
    except (TypeError, ValueError, AttributeError):
        raise HTTPException(status_code=404, detail="Run not found")


def _fetch_run(
    session: Session, user_id: uuid.UUID, run_id: str
) -> PredictionRun:
    uid = _parse_run_uuid(run_id)
    stmt = (
        select(PredictionRun)
        .where(PredictionRun.id == uid, PredictionRun.user_id == user_id)
        .options(selectinload(PredictionRun.items))
    )
    try:
        run = session.execute(stmt).scalar_one_or_none()
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("fetch_run", exc)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


def persist_verified_run(
    session: Session,
    *,
    user_id: uuid.UUID,
    mode: str,
    title: str,
    model_version: str,
    model_sha256: str,
    results: List[Dict[str, Any]],
    processing_ms: Optional[int],
    threshold: float = 0.5,
) -> PredictionRun:
    """Persist a server-verified prediction (one run + one item per result)."""
    if not results:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence unavailable",
        )
    sequences = [str(result["sequence"]).strip().upper() for result in results]
    descriptor_service = get_descriptor_service()
    known_hit_index = get_known_dataset_hit_index()
    run = PredictionRun(
        user_id=user_id,
        client_claim_id=None,
        origin="server_verified",
        mode=mode,
        title=title,
        status="completed",
        input_count=len(results),
        aop_count=sum(1 for result in results if bool(result["is_aop"])),
        threshold=float(threshold),
        model_version=str(model_version),
        model_sha256=str(model_sha256),
        input_hash=compute_input_hash(sequences),
        processing_ms=processing_ms,
        error_message=None,
    )
    for index, (result, sequence) in enumerate(zip(results, sequences)):
        descriptors = result.get("descriptors")
        if not isinstance(descriptors, dict) or not descriptors:
            descriptors = descriptor_metrics(descriptor_service.compute(sequence))
        if "known_dataset_hit" in result:
            known_dataset_hit = result["known_dataset_hit"]
        else:
            known_dataset_hit = known_hit_index.lookup(sequence)
        run.items.append(
            PredictionItem(
                seq_index=index,
                sequence=sequence,
                length=len(sequence),
                probability=float(result["probability"]),
                prediction=int(result["prediction"]),
                is_aop=bool(result["is_aop"]),
                confidence=str(result["confidence"]),
                is_out_of_domain=len(sequence) > 30,
                known_dataset_hit=known_dataset_hit,
                descriptors=descriptors,
            )
        )
    try:
        session.add(run)
        session.commit()
        session.refresh(run)
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("persist_verified_run", exc)
    return run


def _claim_item_rows(
    claim_run, run_id: uuid.UUID
) -> List[Dict[str, Any]]:
    rows = []
    for index, item in enumerate(claim_run.items):
        rows.append(
            {
                "run_id": run_id,
                "seq_index": index,
                "sequence": item.sequence,
                "length": len(item.sequence),
                "probability": float(item.probability),
                "prediction": int(item.prediction),
                "is_aop": bool(item.is_aop),
                "confidence": str(item.confidence),
                "is_out_of_domain": bool(item.is_out_of_domain),
                "known_dataset_hit": item.known_dataset_hit,
                "descriptors": None,
            }
        )
    return rows


def persist_claim_runs(
    session: Session, *, user_id: uuid.UUID, claim: ClaimRequest
) -> ClaimResponse:
    """Idempotently import client-claimed runs (always origin=client_claimed)."""
    created = 0
    skipped = 0
    results: List[ClaimRunResult] = []
    try:
        for claim_run in claim.runs:
            insert_stmt = (
                pg_insert(PredictionRun)
                .values(
                    user_id=user_id,
                    client_claim_id=claim_run.client_claim_id,
                    origin="client_claimed",
                    mode=claim_run.mode,
                    title=claim_run.title,
                    status="completed",
                    input_count=len(claim_run.items),
                    aop_count=sum(
                        1 for item in claim_run.items if bool(item.is_aop)
                    ),
                    threshold=float(claim_run.threshold),
                    model_version=claim_run.model_version,
                    model_sha256="unknown",
                    input_hash=compute_input_hash(
                        item.sequence for item in claim_run.items
                    ),
                    processing_ms=None,
                    error_message=None,
                )
                .on_conflict_do_nothing(
                    constraint="uq_prediction_runs_user_client_claim_id"
                )
                .returning(PredictionRun.id)
            )
            new_id = session.execute(insert_stmt).scalar_one_or_none()
            if new_id is None:
                existing_id = session.execute(
                    select(PredictionRun.id).where(
                        PredictionRun.user_id == user_id,
                        PredictionRun.client_claim_id
                        == claim_run.client_claim_id,
                    )
                ).scalar_one()
                skipped += 1
                results.append(
                    ClaimRunResult(
                        client_claim_id=claim_run.client_claim_id,
                        run_id=str(existing_id),
                        status="existing",
                    )
                )
                continue
            session.execute(insert(PredictionItem), _claim_item_rows(claim_run, new_id))
            created += 1
            results.append(
                ClaimRunResult(
                    client_claim_id=claim_run.client_claim_id,
                    run_id=str(new_id),
                    status="created",
                )
            )
        session.commit()
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("persist_claim_runs", exc)
    return ClaimResponse(
        received=len(claim.runs),
        created=created,
        skipped=skipped,
        runs=results,
    )


def _encode_cursor(run: PredictionRun) -> str:
    payload = {"created_at": _iso_z(run.created_at), "id": str(run.id)}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(cursor: str) -> Tuple[datetime, uuid.UUID]:
    try:
        raw = base64.b64decode(
            cursor.encode("ascii"), altchars=b"-_", validate=True
        )
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor payload must be an object")
        created_at = datetime.fromisoformat(
            str(data["created_at"]).replace("Z", "+00:00")
        )
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        cursor_id = uuid.UUID(str(data["id"]))
        return created_at, cursor_id
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid cursor",
        )


def _like_escape(term: str) -> str:
    return (
        term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )


def list_runs(
    session: Session,
    *,
    user_id: uuid.UUID,
    limit: int,
    cursor: Optional[str] = None,
    mode: Optional[str] = None,
    q: Optional[str] = None,
) -> HistoryListResponse:
    """Cursor-paginated run list, ordered by (created_at DESC, id DESC)."""
    conditions = [PredictionRun.user_id == user_id]
    if mode:
        conditions.append(PredictionRun.mode == mode)
    if q is not None:
        term = q.strip()
        if term:
            pattern = f"%{_like_escape(term)}%"
            sequence_match = (
                select(PredictionItem.id)
                .where(
                    PredictionItem.run_id == PredictionRun.id,
                    PredictionItem.sequence.ilike(pattern, escape="\\"),
                )
                .exists()
            )
            conditions.append(
                or_(
                    PredictionRun.title.ilike(pattern, escape="\\"),
                    sequence_match,
                )
            )
    if cursor is not None:
        cursor_created_at, cursor_id = _decode_cursor(cursor)
        conditions.append(
            or_(
                PredictionRun.created_at < cursor_created_at,
                and_(
                    PredictionRun.created_at == cursor_created_at,
                    PredictionRun.id < cursor_id,
                ),
            )
        )
    stmt = (
        select(PredictionRun)
        .where(*conditions)
        .order_by(PredictionRun.created_at.desc(), PredictionRun.id.desc())
        .limit(limit + 1)
    )
    try:
        rows = list(session.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("list_runs", exc)
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = _encode_cursor(page[-1]) if has_more and page else None
    return HistoryListResponse(
        items=[_run_to_summary(run) for run in page],
        next_cursor=next_cursor,
        limit=limit,
    )


def get_run_detail(
    session: Session, *, user_id: uuid.UUID, run_id: str
) -> RunDetail:
    return _run_to_detail(_fetch_run(session, user_id, run_id))


def update_run_title(
    session: Session, *, user_id: uuid.UUID, run_id: str, title: str
) -> RunDetail:
    uid = _parse_run_uuid(run_id)
    try:
        result = session.execute(
            update(PredictionRun)
            .where(PredictionRun.id == uid, PredictionRun.user_id == user_id)
            .values(title=title)
        )
        if result.rowcount == 0:
            session.rollback()
            raise HTTPException(status_code=404, detail="Run not found")
        session.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("update_run_title", exc)
    return get_run_detail(session, user_id=user_id, run_id=run_id)


def delete_run(
    session: Session, *, user_id: uuid.UUID, run_id: str
) -> None:
    uid = _parse_run_uuid(run_id)
    try:
        result = session.execute(
            delete(PredictionRun).where(
                PredictionRun.id == uid, PredictionRun.user_id == user_id
            )
        )
        if result.rowcount == 0:
            session.rollback()
            raise HTTPException(status_code=404, detail="Run not found")
        session.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        session.rollback()
        raise _persistence_unavailable("delete_run", exc)
