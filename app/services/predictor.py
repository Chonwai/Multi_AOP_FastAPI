"""
Prediction Service
Handles prediction logic for single and batch sequences
"""

from typing import List, Dict, Any, Optional
import torch
import time

from app.config import settings
from app.core.data.dataloader import create_in_memory_loader
from app.core.data.v2_encoding import SEQ_LENGTH as V2_WINDOW_LENGTH, window_spans
from app.services.model_manager import ModelManager
from app.utils.exceptions import ModelLoadError, PredictionError, ValidationError
from app.utils.validators import validate_sequence, validate_sequences
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


class PredictionService:
    """
    Prediction service for AOP prediction
    
    Uses ModelManager to get the model and processes sequences
    through the data pipeline for prediction.
    """
    
    def __init__(self, model_manager: Optional[ModelManager] = None):
        """
        Initialize prediction service
        
        Args:
            model_manager: ModelManager instance (creates new if None)
        """
        self.model_manager = model_manager or ModelManager()
        self.seq_length = settings.SEQ_LENGTH
        self.batch_size = settings.BATCH_SIZE

    def _get_model_version(self) -> str:
        """Read the version from the manager, falling back to explicit config."""
        getter = getattr(self.model_manager, "get_model_version", None)
        if callable(getter):
            version = getter()
            if version in ("v1", "v2"):
                return version
        return getattr(settings, "MODEL_VERSION", "v1")

    def _get_max_input_length(self) -> int:
        """Return the request-length limit for the active track."""
        if self._get_model_version() == "v2":
            getter = getattr(self.model_manager, "get_max_input_length", None)
            if callable(getter):
                return int(getter())
            return int(getattr(settings, "V2_MAX_INPUT_LENGTH", 200))
        return self.seq_length

    def _get_confidence(self, probability: float) -> str:
        distance_from_threshold = abs(probability - 0.5)

        if distance_from_threshold >= 0.3:
            return "high"
        elif distance_from_threshold >= 0.15:
            return "medium"
        else:
            return "low"

    def _infer_window_probabilities(
        self,
        windows: List[str],
        model: torch.nn.Module,
        device: torch.device,
    ) -> List[float]:
        """Run v2 50-AA windows in order and return one probability per window."""
        data_loader = create_in_memory_loader(
            sequences=windows,
            batch_size=self.batch_size,
            seq_length=V2_WINDOW_LENGTH,
            shuffle=False,
        )
        probabilities: List[float] = []
        with torch.inference_mode():
            for batch in data_loader:
                _, _, _, _, _, outputs = model(
                    batch["sequences"].to(device),
                    batch["x"].to(device),
                    batch["edge_index"].to(device),
                    batch["edge_attr"].to(device),
                    batch["batch"].to(device),
                )
                probabilities.extend(
                    float(value) for value in outputs.detach().cpu().reshape(-1).tolist()
                )
        return probabilities

    def _build_result(
        self, sequence: str, probability: float, model_version: str
    ) -> Dict[str, Any]:
        prediction = 1 if probability > 0.5 else 0
        return {
            "sequence": sequence,
            "prediction": int(prediction),
            "probability": float(probability),
            "confidence": self._get_confidence(probability),
            "is_aop": bool(prediction == 1),
            "model_version": model_version,
        }

    def _predict_single_v2(
        self,
        normalized_sequence: str,
        model: torch.nn.Module,
        device: torch.device,
        model_version: str,
    ) -> Dict[str, Any]:
        spans = window_spans(
            normalized_sequence, window=V2_WINDOW_LENGTH, stride=25
        )
        windows = [normalized_sequence[start:end] for start, end in spans]
        probabilities = self._infer_window_probabilities(windows, model, device)
        if len(probabilities) != len(windows):
            raise PredictionError(
                "Window prediction count mismatch", normalized_sequence
            )
        return self._build_result(
            normalized_sequence, max(probabilities), model_version
        )

    def _predict_batch_v2(
        self,
        normalized_sequences: List[str],
        model: torch.nn.Module,
        device: torch.device,
        model_version: str,
    ) -> List[Dict[str, Any]]:
        window_strings: List[str] = []
        window_counts: List[int] = []
        for sequence in normalized_sequences:
            spans = window_spans(sequence, window=V2_WINDOW_LENGTH, stride=25)
            windows = [sequence[start:end] for start, end in spans]
            window_counts.append(len(windows))
            window_strings.extend(windows)

        probabilities = self._infer_window_probabilities(
            window_strings, model, device
        )
        if len(probabilities) != len(window_strings):
            raise PredictionError("Window prediction count mismatch")

        results: List[Dict[str, Any]] = []
        offset = 0
        for sequence, count in zip(normalized_sequences, window_counts):
            sequence_probabilities = probabilities[offset : offset + count]
            offset += count
            results.append(
                self._build_result(
                    sequence, max(sequence_probabilities), model_version
                )
            )
        return results
    
    def predict_single(self, sequence: str) -> Dict[str, Any]:
        """
        Predict AOP for a single sequence
        
        Args:
            sequence: Amino acid sequence string
        
        Returns:
            Dictionary containing prediction results:
            - sequence: Input sequence
            - prediction: Binary prediction (0 or 1)
            - probability: Prediction probability (0-1)
            - confidence: Confidence level (low/medium/high)
            - is_aop: Boolean indicating if predicted as AOP
        
        Raises:
            ModelLoadError: If the model is unavailable
            ValidationError: If sequence validation fails
            PredictionError: If prediction fails
        """
        try:
            version = self._get_model_version()
            max_length = self._get_max_input_length()
            # Validate and normalize sequence
            is_valid, error_msg, normalized_seq = validate_sequence(
                sequence,
                max_length=max_length
            )
            
            if not is_valid:
                raise ValidationError(error_msg, "sequence")
            
            # Get model
            model = self.model_manager.get_model()
            device = self.model_manager.get_device()
            version = self._get_model_version()

            if version == "v2":
                return self._predict_single_v2(
                    normalized_seq, model, device, version
                )
            
            # Create data loader
            data_loader = create_in_memory_loader(
                sequences=[normalized_seq],
                batch_size=1,
                seq_length=self.seq_length,
                shuffle=False
            )
            
            # Perform prediction
            # inference_mode: faster than no_grad and disables autograd entirely
            with torch.inference_mode():
                for batch in data_loader:
                    # Move data to device
                    sequences = batch['sequences'].to(device)
                    x = batch['x'].to(device)
                    edge_index = batch['edge_index'].to(device)
                    edge_attr = batch['edge_attr'].to(device)
                    batch_idx = batch['batch'].to(device)
                    
                    # Forward pass
                    _, _, _, _, _, outputs = model(
                        sequences, x, edge_index, edge_attr, batch_idx
                    )
                    
                    # Extract probability
                    probability = outputs.squeeze().cpu().item()
                    prediction = 1 if probability > 0.5 else 0
                    
                    # Determine confidence
                    confidence = self._get_confidence(probability)
                    
                    return {
                        "sequence": normalized_seq,
                        "prediction": int(prediction),
                        "probability": float(probability),
                        "confidence": confidence,
                        "is_aop": bool(prediction == 1),
                        "model_version": version,
                    }
            
            raise PredictionError("No prediction result returned", sequence)
            
        except ValidationError:
            raise
        except ModelLoadError:
            raise
        except Exception as e:
            logger.error(f"Prediction error for sequence '{sequence[:20]}...': {str(e)}")
            raise PredictionError(str(e), sequence) from e
    
    def predict_batch(self, sequences: List[str]) -> Dict[str, Any]:
        """
        Predict AOP for a batch of sequences
        
        Args:
            sequences: List of amino acid sequence strings
        
        Returns:
            Dictionary containing:
            - total: Total number of sequences
            - results: List of prediction results (same format as predict_single)
            - processing_time_seconds: Time taken for prediction
        
        Raises:
            ModelLoadError: If the model is unavailable
            ValidationError: If batch validation fails
            PredictionError: If prediction fails
        """
        start_time = time.time()
        
        try:
            version = self._get_model_version()
            max_length = self._get_max_input_length()
            # Validate sequences
            is_valid, error_msg, normalized_sequences = validate_sequences(
                sequences,
                max_length=max_length,
                max_batch_size=settings.MAX_BATCH_SIZE
            )
            
            if not is_valid:
                raise ValidationError(error_msg, "sequences")
            
            # Get model
            model = self.model_manager.get_model()
            device = self.model_manager.get_device()
            version = self._get_model_version()

            if version == "v2":
                results = self._predict_batch_v2(
                    normalized_sequences, model, device, version
                )
                processing_time = time.time() - start_time
                return {
                    "total": len(results),
                    "results": results,
                    "processing_time_seconds": round(processing_time, 3),
                    "model_version": version,
                }
            
            # Create data loader
            data_loader = create_in_memory_loader(
                sequences=normalized_sequences,
                batch_size=self.batch_size,
                seq_length=self.seq_length,
                shuffle=False
            )
            
            # Perform batch prediction
            all_results = []
            with torch.inference_mode():
                for batch in data_loader:
                    # Move data to device
                    sequences_tensor = batch['sequences'].to(device)
                    x = batch['x'].to(device)
                    edge_index = batch['edge_index'].to(device)
                    edge_attr = batch['edge_attr'].to(device)
                    batch_idx = batch['batch'].to(device)
                    
                    # Forward pass
                    _, _, _, _, _, outputs = model(
                        sequences_tensor, x, edge_index, edge_attr, batch_idx
                    )
                    
                    # Process outputs
                    probabilities = outputs.squeeze().cpu().numpy()
                    if probabilities.ndim == 0:
                        probabilities = [probabilities.item()]
                    else:
                        probabilities = probabilities.tolist()
                    
                    # Create results for this batch
                    batch_start_idx = len(all_results)
                    for i, prob in enumerate(probabilities):
                        seq_idx = batch_start_idx + i
                        if seq_idx < len(normalized_sequences):
                            probability = float(prob)
                            prediction = 1 if probability > 0.5 else 0
                            confidence = self._get_confidence(probability)
                            
                            all_results.append({
                                "sequence": normalized_sequences[seq_idx],
                                "prediction": int(prediction),
                                "probability": probability,
                                "confidence": confidence,
                                "is_aop": bool(prediction == 1),
                                "model_version": version,
                            })
            
            processing_time = time.time() - start_time
            
            return {
                "total": len(all_results),
                "results": all_results,
                "processing_time_seconds": round(processing_time, 3),
                "model_version": version,
            }
            
        except ValidationError:
            raise
        except ModelLoadError:
            raise
        except Exception as e:
            logger.error(f"Batch prediction error: {str(e)}")
            raise PredictionError(f"Batch prediction failed: {str(e)}") from e
