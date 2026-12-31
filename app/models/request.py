"""
Request models for API endpoints
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.utils import validators


def _max_sequence_length() -> int:
    """Return the active track's request-length limit."""
    getter = getattr(settings, "get_max_input_length", None)
    if callable(getter):
        return int(getter())
    if getattr(settings, "MODEL_VERSION", "v1") == "v2":
        return int(getattr(settings, "V2_MAX_INPUT_LENGTH", 200))
    return int(settings.SEQ_LENGTH)


class SinglePredictionRequest(BaseModel):
    """
    Request model for single sequence prediction
    
    Attributes:
        sequence: Amino acid sequence string
    """
    sequence: str = Field(
        ...,
        description="Amino acid sequence to predict"
    )
    save: bool = Field(
        default=True,
        description="Persist the run when the caller is authenticated"
    )
    
    @field_validator('sequence')
    @classmethod
    def validate_sequence(cls, v: str) -> str:
        """Validate and normalize sequence"""
        is_valid, error_msg, normalized = validators.validate_sequence(
            v,
            max_length=_max_sequence_length(),
        )
        if not is_valid:
            raise ValueError(error_msg)
        return normalized
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "sequence": "MKLLVVVFCLVLAAP"
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    """
    Request model for batch sequence prediction
    
    Attributes:
        sequences: List of amino acid sequence strings
    """
    sequences: List[str] = Field(
        ...,
        description="List of amino acid sequences to predict"
    )
    save: bool = Field(
        default=True,
        description="Persist the run when the caller is authenticated"
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional run title (max 200 characters)"
    )

    @field_validator('title')
    @classmethod
    def validate_title(cls, v: Optional[str]) -> Optional[str]:
        """Trim the optional title; reject overlong titles using a constant."""
        if v is None:
            return None
        stripped = v.strip()
        if not stripped:
            return None
        if len(stripped) > 200:
            raise ValueError("Title must be at most 200 characters")
        return stripped
    
    @field_validator('sequences')
    @classmethod
    def validate_sequences(cls, v: List[str]) -> List[str]:
        """Validate and normalize sequences"""
        is_valid, error_msg, normalized = validators.validate_sequences(
            v,
            max_length=_max_sequence_length(),
            max_batch_size=settings.MAX_BATCH_SIZE,
        )
        if not is_valid:
            raise ValueError(error_msg)
        return normalized
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "sequences": [
                    "MKLLVVVFCLVLAAP",
                    "ACDEFGHIKLMNPQRSTVWY"
                ]
            }
        }
    }


class DescriptorRequest(BaseModel):
    """Request model for physicochemical descriptors (no model inference)."""

    sequences: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="One to 100 amino-acid sequences (2-200 AA each)",
    )

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, v: List[str]) -> List[str]:
        is_valid, error_msg, normalized = validators.validate_sequences(
            v,
            max_length=200,
            max_batch_size=100,
        )
        if not is_valid:
            raise ValueError(error_msg)
        return normalized

    model_config = {
        "json_schema_extra": {
            "example": {"sequences": ["WL", "ACDEFGHIKLMNPQRSTVWY"]}
        }
    }
