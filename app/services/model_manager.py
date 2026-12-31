"""
Model Manager (Singleton Pattern)
Manages the lifecycle of the PyTorch model

Modified to use CoreAdapter for loading upstream core algorithm models.
"""

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import torch

from app.config import settings
from app.adapters.core_adapter import get_core_adapter
from app.utils.exceptions import ModelLoadError
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    """Return current UTC time as ISO-8601 string with Z suffix (timezone-safe)."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ModelManager:
    """
    Model Manager using Singleton Pattern
    
    Ensures the model is loaded only once and provides thread-safe access.
    The model is loaded lazily on first access.
    """
    _instance: Optional['ModelManager'] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern implementation with thread safety"""
        if cls._instance is None:
            with cls._lock:
                # Double-check locking pattern
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize model manager (only called once due to singleton)"""
        if self._initialized:
            return
        
        self._model: Optional[torch.nn.Module] = None
        self._device: Optional[torch.device] = None
        self._model_path: Optional[Path] = None
        self._loaded_at: Optional[str] = None
        self._model_sha256: Optional[str] = None
        self._model_version: Optional[str] = None
        self._encoding_version: Optional[str] = None
        self._graph_mode: Optional[str] = None
        self._load_lock = threading.RLock()
        self._initialized = True
    
    def load_model(self, model_path: Optional[str] = None, device: Optional[str] = None) -> torch.nn.Module:
        """
        Load the model (thread-safe)
        
        Args:
            model_path: Path to model file (uses config if None)
            device: Device to load model on (uses config if None)
        
        Returns:
            Loaded model instance
        
        Raises:
            ModelLoadError: If model loading fails
        """
        with self._load_lock:
            if self._model is not None:
                logger.info("Model already loaded, returning existing instance")
                return self._model
            
            try:
                # Determine model path
                if model_path is None:
                    model_path = settings.get_model_path()
                else:
                    model_path = Path(model_path)
                    if not model_path.is_absolute():
                        project_root = Path(__file__).parent.parent.parent
                        model_path = project_root / model_path
                    model_path = model_path.resolve()
                
                self._model_path = model_path
                
                # Check if model file exists
                if not model_path.exists():
                    raise FileNotFoundError(f"Model file not found: {model_path}")
                
                # Determine device
                if device is None:
                    device_str = settings.DEVICE
                else:
                    device_str = device
                
                if device_str == "cuda" and not torch.cuda.is_available():
                    logger.warning("CUDA requested but not available, falling back to CPU")
                    device_str = "cpu"
                
                self._device = torch.device(device_str)
                
                logger.info(f"Loading model from {model_path} on device {self._device}")
                
                # Use CoreAdapter to load model from upstream core algorithm
                # This delegates to predict/aop_def.py CombinedModel
                adapter = get_core_adapter()
                model = adapter.load_model(str(model_path), self._device)
                metadata = getattr(adapter, "last_load_metadata", {}) or {}
                
                # Model is already loaded and configured by adapter
                # No need for manual checkpoint loading or state_dict filtering
                
                self._model_sha256 = metadata.get("model_sha256")
                self._model_version = metadata.get("model_version") or getattr(
                    settings, "MODEL_VERSION", "v1"
                )
                self._encoding_version = metadata.get("encoding_version") or self._model_version
                self._graph_mode = metadata.get("graph_mode") or (
                    "free_aa"
                    if self._model_version == "v1"
                    else getattr(settings, "V2_GRAPH_MODE", "free_aa")
                )
                self._model = model
                self._loaded_at = _utc_now_iso()
                
                logger.info(f"Model loaded successfully via CoreAdapter on {self._device}")
                return self._model
                
            except Exception as e:
                self._model = None
                self._device = None
                self._loaded_at = None
                self._model_sha256 = None
                self._model_version = None
                self._encoding_version = None
                self._graph_mode = None
                error_msg = str(e)
                logger.error(f"Failed to load model: {error_msg}")
                raise ModelLoadError(
                    error_msg,
                    str(self._model_path) if self._model_path else None,
                ) from e
    
    def get_model(self) -> torch.nn.Module:
        """
        Get the loaded model (loads if not already loaded)
        
        Returns:
            Model instance
        
        Raises:
            ModelLoadError: If model is not loaded and loading fails
        """
        if self._model is None:
            return self.load_model()
        return self._model
    
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self._model is not None
    
    def get_device(self) -> Optional[torch.device]:
        """Get the device the model is loaded on"""
        return self._device
    
    def get_model_path(self) -> Optional[Path]:
        """Get the path to the loaded model"""
        return self._model_path
    
    def get_loaded_at(self) -> Optional[str]:
        """Get the ISO-8601 timestamp when the model was loaded (None if not loaded)"""
        return self._loaded_at

    def get_model_sha256(self) -> Optional[str]:
        """Get the SHA-256 digest of the loaded model (None if unavailable)"""
        return self._model_sha256

    def get_model_version(self) -> str:
        """Get the active model track (v1/v2), defaulting to the configured track."""
        return self._model_version or getattr(settings, "MODEL_VERSION", "v1")

    def get_encoding_version(self) -> str:
        """Get the encoding track bound to the loaded model."""
        if self._encoding_version:
            return self._encoding_version
        return "v2" if self.get_model_version() == "v2" else "v1"

    def get_graph_mode(self) -> str:
        """Get the molecular graph mode bound to the active track."""
        if self._graph_mode:
            return self._graph_mode
        if self.get_model_version() == "v2":
            return getattr(settings, "V2_GRAPH_MODE", "free_aa")
        return "free_aa"

    def get_max_input_length(self) -> int:
        """Get the maximum accepted sequence length for the active track."""
        if self.get_model_version() == "v2":
            return int(getattr(settings, "V2_MAX_INPUT_LENGTH", 200))
        return int(getattr(settings, "SEQ_LENGTH", 50))

    def get_seq_length(self) -> int:
        """Get the model input/window length for the active track."""
        if self.get_model_version() == "v2":
            return 50
        return int(getattr(settings, "SEQ_LENGTH", 50))
    
    def reload_model(self, model_path: Optional[str] = None, device: Optional[str] = None) -> torch.nn.Module:
        """
        Reload the model (useful for testing or model updates)
        
        Args:
            model_path: Path to model file
            device: Device to load model on
        
        Returns:
            Reloaded model instance
        """
        with self._load_lock:
            self._model = None
            self._device = None
            self._loaded_at = None
            self._model_sha256 = None
            self._model_version = None
            self._encoding_version = None
            self._graph_mode = None
            return self.load_model(model_path, device)
