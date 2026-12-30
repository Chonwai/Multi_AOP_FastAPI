"""
Request models for API endpoints
"""

from typing import List
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.utils import validators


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
    
    @field_validator('sequence')
    @classmethod
    def validate_sequence(cls, v: str) -> str:
        """Validate and normalize sequence"""
        is_valid, error_msg, normalized = validators.validate_sequence(
            v,
            max_length=settings.SEQ_LENGTH,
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
    
    @field_validator('sequences')
    @classmethod
    def validate_sequences(cls, v: List[str]) -> List[str]:
        """Validate and normalize sequences"""
        is_valid, error_msg, normalized = validators.validate_sequences(
            v,
            max_length=settings.SEQ_LENGTH,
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

