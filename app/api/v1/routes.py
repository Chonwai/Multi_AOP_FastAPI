"""
API v1 routes
"""

import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.models.request import (
    SinglePredictionRequest,
    BatchPredictionRequest,
    DescriptorRequest,
)
from app.models.response import (
    SinglePredictionResponse,
    BatchPredictionResponse,
    DescriptorsResponse,
    BenchmarksResponse,
    ModelInfoResponse,
    PredictionResult
)
from app.api.dependencies import PredictionServiceDep, ModelManagerDep
from app.api.rate_limit import rate_limit_optional
from app.api.v1.history_routes import history_router
from app.auth.dependencies import OptionalUserDep
from app.config import settings
from app.db.session import database_configured, get_optional_db
from app.services import benchmarks as benchmark_service
from app.services import history as history_service
from app.services.descriptors import descriptor_metrics, get_descriptor_service
from app.services.known_dataset import get_known_dataset_hit_index
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

# Create API router
router = APIRouter(prefix="/api/v1", tags=["prediction"])
router.include_router(history_router)


def _manager_field(model_manager, getter_name: str, fallback):
    """Read an optional model-manager field while keeping legacy test doubles working."""
    getter = getattr(model_manager, getter_name, None)
    if callable(getter):
        return getter()
    return fallback


def _model_sha256_for_persistence(model_manager) -> str:
    """Return a non-empty checkpoint SHA or fail closed before writing history."""
    getter = getattr(model_manager, "get_model_sha256", None)
    value = getter() if callable(getter) else None
    if not value or not str(value).strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence unavailable",
        )
    return str(value)


def _enrich_prediction_result(
    result: dict, descriptor_service, known_hit_index
) -> dict:
    """Attach computed descriptors and known-dataset provenance to a result."""
    described = descriptor_service.compute(result["sequence"])
    return {
        **result,
        "sequence": described["sequence"],
        "is_out_of_domain": described["is_out_of_domain"],
        "descriptors": descriptor_metrics(described),
        "known_dataset_hit": known_hit_index.lookup(described["sequence"]),
    }


@router.post(
    "/predict/single",
    response_model=SinglePredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict single sequence",
    description="Predict whether a single amino acid sequence is an AOP (Antioxidant Peptide)"
)
def predict_single(
    request: SinglePredictionRequest,
    prediction_service: PredictionServiceDep,
    model_manager: ModelManagerDep,
    user: OptionalUserDep,
    _rate_limit=Depends(rate_limit_optional),
    db: Optional[Session] = Depends(get_optional_db),
) -> SinglePredictionResponse:
    """
    Predict AOP for a single sequence.

    Guests (or save=false) receive an ephemeral run_id and are never written
    to the database. Authenticated callers with save=true persist the run as
    origin='server_verified'.

    Validation and prediction errors are translated by app.api.middleware.
    """
    logger.info(f"Single prediction request for sequence: {request.sequence[:20]}...")
    should_persist = user is not None and request.save
    if should_persist and not database_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence unavailable",
        )

    started = time.perf_counter()
    raw_result = prediction_service.predict_single(request.sequence)
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))

    result = _enrich_prediction_result(
        raw_result,
        get_descriptor_service(),
        get_known_dataset_hit_index(),
    )
    model_version = result.get("model_version", settings.MODEL_VERSION)
    sequence = result["sequence"]
    is_out_of_domain = result["is_out_of_domain"]

    run_id: Optional[str] = None
    persisted = False
    if should_persist:
        model_sha256 = _model_sha256_for_persistence(model_manager)
        if db is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Persistence unavailable",
            )
        run = history_service.persist_verified_run(
            db,
            user_id=user.id,
            mode="single",
            title="Single prediction",
            model_version=str(model_version),
            model_sha256=model_sha256,
            results=[result],
            processing_ms=elapsed_ms,
        )
        run_id = str(run.id)
        persisted = True
    else:
        run_id = str(uuid.uuid4())

    return SinglePredictionResponse(
        sequence=sequence,
        prediction=result["prediction"],
        probability=result["probability"],
        confidence=result["confidence"],
        is_aop=result["is_aop"],
        model_version=model_version,
        message="Prediction completed successfully",
        run_id=run_id,
        persisted=persisted,
        is_out_of_domain=is_out_of_domain,
        known_dataset_hit=result["known_dataset_hit"],
        descriptors=result["descriptors"],
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict batch of sequences",
    description="Predict whether multiple amino acid sequences are AOPs (Antioxidant Peptides)"
)
def predict_batch(
    request: BatchPredictionRequest,
    prediction_service: PredictionServiceDep,
    model_manager: ModelManagerDep,
    user: OptionalUserDep,
    _rate_limit=Depends(rate_limit_optional),
    db: Optional[Session] = Depends(get_optional_db),
) -> BatchPredictionResponse:
    """
    Predict AOP for a batch of sequences.

    Guests (or save=false) receive an ephemeral run_id and are never written
    to the database. Authenticated callers with save=true persist the run as
    origin='server_verified'.

    Validation and prediction errors are translated by app.api.middleware.
    """
    logger.info(f"Batch prediction request for {len(request.sequences)} sequences")
    should_persist = user is not None and request.save
    if should_persist and not database_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence unavailable",
        )

    result = prediction_service.predict_batch(request.sequences)

    descriptor_service = get_descriptor_service()
    known_hit_index = get_known_dataset_hit_index()
    enriched_results = [
        _enrich_prediction_result(item, descriptor_service, known_hit_index)
        for item in result["results"]
    ]

    # Convert results to PredictionResult objects
    prediction_results = [
        PredictionResult(
            sequence=r["sequence"],
            prediction=r["prediction"],
            probability=r["probability"],
            confidence=r["confidence"],
            is_aop=r["is_aop"],
            model_version=r.get("model_version", result.get("model_version", settings.MODEL_VERSION)),
            is_out_of_domain=r["is_out_of_domain"],
            known_dataset_hit=r["known_dataset_hit"],
            descriptors=r["descriptors"],
        )
        for r in enriched_results
    ]

    model_version = result.get("model_version", settings.MODEL_VERSION)
    run_id: Optional[str] = None
    persisted = False
    if should_persist:
        model_sha256 = _model_sha256_for_persistence(model_manager)
        if db is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Persistence unavailable",
            )
        title = request.title or f"Batch {result['total']} peptides"
        run = history_service.persist_verified_run(
            db,
            user_id=user.id,
            mode="batch",
            title=title,
            model_version=str(model_version),
            model_sha256=model_sha256,
            results=enriched_results,
            processing_ms=int(
                round(float(result.get("processing_time_seconds", 0.0)) * 1000)
            ),
        )
        run_id = str(run.id)
        persisted = True
    else:
        run_id = str(uuid.uuid4())

    return BatchPredictionResponse(
        total=result["total"],
        results=prediction_results,
        processing_time_seconds=result["processing_time_seconds"],
        model_version=model_version,
        run_id=run_id,
        persisted=persisted,
    )


@router.post(
    "/descriptors",
    response_model=DescriptorsResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute physicochemical descriptors",
    description=(
        "Compute physicochemical descriptors for 1-100 standard amino-acid "
        "sequences (2-200 AA each) without loading or invoking PyTorch."
    ),
)
def compute_descriptors(
    request: DescriptorRequest,
    _user: OptionalUserDep,
    _rate_limit=Depends(rate_limit_optional),
) -> DescriptorsResponse:
    descriptor_service = get_descriptor_service()
    try:
        results = [
            descriptor_service.compute(sequence)
            for sequence in request.sequences
        ]
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    return DescriptorsResponse(total=len(results), results=results)


@router.get(
    "/benchmarks",
    response_model=BenchmarksResponse,
    status_code=status.HTTP_200_OK,
    summary="Get benchmark results",
    description=(
        "Return unified benchmark rows from result_Sep12_mean.csv and "
        "seq_model_mean.csv plus dataset dedup/conflict transparency."
    ),
)
def get_benchmarks() -> BenchmarksResponse:
    try:
        payload = benchmark_service.build_benchmarks_response()
    except benchmark_service.BenchmarkDataError as exc:
        logger.error(
            "Benchmark data unavailable: %s", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Benchmark data temporarily unavailable",
        ) from exc
    return BenchmarksResponse(**payload)


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Get model information",
    description="Get information about the loaded model"
)
async def get_model_info(
    model_manager: ModelManagerDep
) -> ModelInfoResponse:
    """
    Get model information
    
    Args:
        model_manager: ModelManager instance (injected)
    
    Returns:
        ModelInfoResponse with model information
    
    Raises:
        HTTPException: 503 if the model is not loaded
    """
    if not model_manager.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please wait for model initialization."
        )

    model_path = model_manager.get_model_path()
    device = model_manager.get_device()
    loaded_at = model_manager.get_loaded_at()
    model_version = _manager_field(
        model_manager, "get_model_version", settings.MODEL_VERSION
    )
    encoding_version = _manager_field(
        model_manager, "get_encoding_version", model_version
    )
    graph_mode = _manager_field(
        model_manager,
        "get_graph_mode",
        "free_aa" if model_version == "v1" else settings.V2_GRAPH_MODE,
    )
    max_input_length = _manager_field(
        model_manager,
        "get_max_input_length",
        settings.SEQ_LENGTH if model_version == "v1" else settings.V2_MAX_INPUT_LENGTH,
    )
    seq_length = _manager_field(
        model_manager,
        "get_seq_length",
        50 if model_version == "v2" else settings.SEQ_LENGTH,
    )

    return ModelInfoResponse(
        model_version=model_version,
        model_path=str(model_path) if model_path else str(settings.get_model_path()),
        model_sha256=model_manager.get_model_sha256(),
        device=str(device) if device else settings.DEVICE,
        seq_length=seq_length,
        train_length_range=[2, 30],
        loaded_at=loaded_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        is_loaded=True,
        encoding_version=encoding_version,
        max_input_length=max_input_length,
        graph_mode=graph_mode,
    )
