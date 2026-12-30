"""
API v1 routes
"""

from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, status

from app.models.request import SinglePredictionRequest, BatchPredictionRequest
from app.models.response import (
    SinglePredictionResponse,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionResult
)
from app.api.dependencies import PredictionServiceDep, ModelManagerDep
from app.config import settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

# Create API router
router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post(
    "/predict/single",
    response_model=SinglePredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict single sequence",
    description="Predict whether a single amino acid sequence is an AOP (Antioxidant Peptide)"
)
def predict_single(
    request: SinglePredictionRequest,
    prediction_service: PredictionServiceDep
) -> SinglePredictionResponse:
    """
    Predict AOP for a single sequence
    
    Args:
        request: Single prediction request containing sequence
        prediction_service: PredictionService instance (injected)
    
    Returns:
        SinglePredictionResponse with prediction results
    
    Validation and prediction errors are translated by app.api.middleware.
    """
    logger.info(f"Single prediction request for sequence: {request.sequence[:20]}...")
    result = prediction_service.predict_single(request.sequence)

    return SinglePredictionResponse(
        sequence=result["sequence"],
        prediction=result["prediction"],
        probability=result["probability"],
        confidence=result["confidence"],
        is_aop=result["is_aop"],
        message="Prediction completed successfully"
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
    prediction_service: PredictionServiceDep
) -> BatchPredictionResponse:
    """
    Predict AOP for a batch of sequences
    
    Args:
        request: Batch prediction request containing list of sequences
        prediction_service: PredictionService instance (injected)
    
    Returns:
        BatchPredictionResponse with prediction results for all sequences
    
    Validation and prediction errors are translated by app.api.middleware.
    """
    logger.info(f"Batch prediction request for {len(request.sequences)} sequences")
    result = prediction_service.predict_batch(request.sequences)

    # Convert results to PredictionResult objects
    prediction_results = [
        PredictionResult(
            sequence=r["sequence"],
            prediction=r["prediction"],
            probability=r["probability"],
            confidence=r["confidence"],
            is_aop=r["is_aop"]
        )
        for r in result["results"]
    ]

    return BatchPredictionResponse(
        total=result["total"],
        results=prediction_results,
        processing_time_seconds=result["processing_time_seconds"]
    )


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

    return ModelInfoResponse(
        model_version="1.0.0",
        model_path=str(model_path) if model_path else settings.MODEL_PATH,
        model_sha256=model_manager.get_model_sha256(),
        device=str(device) if device else settings.DEVICE,
        seq_length=settings.SEQ_LENGTH,
        train_length_range=[2, 30],
        loaded_at=loaded_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        is_loaded=True
    )
