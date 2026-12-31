"""
FastAPI application entry point
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.utils.logging_config import setup_logging, get_logger
from app.services.model_manager import ModelManager
from app.api.v1.routes import router as v1_router
from app.api.middleware import register_exception_handlers
from app.models.response import HealthResponse

# Setup logging
setup_logging()
logger = get_logger(__name__)


def _utc_now_iso() -> str:
    """Return current UTC time as ISO-8601 string with Z suffix (timezone-safe)."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: pre-load model on startup, cleanup on shutdown."""
    logger.info("Starting Multi-AOP FastAPI application")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"API running on {settings.API_HOST}:{settings.API_PORT}")
    logger.info(f"Model version: {settings.MODEL_VERSION}")
    logger.info(f"Model path: {settings.get_model_path()}")
    logger.info(f"Device: {settings.DEVICE}")

    # Pre-load model on startup (optional, model will be loaded lazily if not done here)
    try:
        model_manager = ModelManager()
        if not model_manager.is_loaded():
            logger.info("Pre-loading model on startup...")
            model_manager.load_model()
            logger.info("Model loaded successfully on startup")
        else:
            logger.info("Model already loaded")
    except Exception as e:
        logger.warning(f"Failed to pre-load model on startup: {str(e)}")
        logger.warning("Model will be loaded lazily on first prediction request")

    logger.info("Application startup complete")
    yield
    logger.info("Shutting down Multi-AOP FastAPI application")


# Initialize FastAPI app (lifespan replaces deprecated on_event)
app = FastAPI(
    title="Multi-AOP Prediction API",
    description="API for predicting antioxidant peptides using multi-view deep learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Register exception handlers
register_exception_handlers(app)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(v1_router)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Multi-AOP Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "api_version": "v1"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns:
        Health status with model loading information
    """
    try:
        model_manager = ModelManager()
        model_loaded = model_manager.is_loaded()
        
        status_value = "healthy" if model_loaded else "unhealthy"
        message = "" if model_loaded else "Model not loaded. Please wait for initialization."
        
        return HealthResponse(
            status=status_value,
            model_loaded=model_loaded,
            timestamp=_utc_now_iso(),
            environment=settings.ENVIRONMENT,
            message=message
        )
    except Exception as e:
        logger.error(f"Error in health check: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            timestamp=_utc_now_iso(),
            environment=settings.ENVIRONMENT,
            message=f"Health check failed: {str(e)}"
        )
