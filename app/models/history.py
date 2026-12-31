"""Pydantic request/response models for history, claim and bookmarks (T04)."""

from __future__ import annotations

import math
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.utils import validators

MAX_SEQUENCE_LENGTH = 200
MAX_TITLE_LENGTH = 200
MAX_CLAIM_RUNS = 50
MAX_CLAIM_ITEMS = 100


def derive_confidence(probability: float) -> str:
    """Same confidence bands used by PredictionService."""
    distance = abs(probability - 0.5)
    if distance >= 0.3:
        return "high"
    if distance >= 0.15:
        return "medium"
    return "low"


def _require_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


class RunSummary(BaseModel):
    id: str
    client_claim_id: Optional[str] = None
    title: Optional[str] = None
    mode: str
    status: str
    origin: str
    input_count: int
    aop_count: int
    threshold: float
    model_version: str
    model_sha256: str
    input_hash: str
    processing_ms: Optional[int] = None
    error_message: Optional[str] = None
    created_at: str


class RunItem(BaseModel):
    id: str
    seq_index: int
    sequence: str
    length: int
    probability: float
    prediction: int
    is_aop: bool
    confidence: str
    is_out_of_domain: bool
    known_dataset_hit: Optional[str] = None
    descriptors: Optional[dict] = None
    created_at: str


class RunDetail(RunSummary):
    items: List[RunItem]


class HistoryListResponse(BaseModel):
    items: List[RunSummary]
    next_cursor: Optional[str] = None
    limit: int


class HistoryUpdateRequest(BaseModel):
    title: str

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Title must be a string")
        stripped = v.strip()
        if not 1 <= len(stripped) <= MAX_TITLE_LENGTH:
            raise ValueError(
                f"Title must be between 1 and {MAX_TITLE_LENGTH} characters"
            )
        return stripped


class ClaimItem(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    seq_index: Optional[int] = None
    sequence: str
    probability: float
    prediction: int
    confidence: Optional[Literal["low", "medium", "high"]] = None
    is_aop: Optional[bool] = None
    is_out_of_domain: Optional[bool] = None
    known_dataset_hit: Optional[str] = Field(default=None, max_length=200)

    @field_validator("seq_index", mode="before")
    @classmethod
    def validate_seq_index_type(cls, v):
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("seq_index must be an integer")
        return v

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, v: str) -> str:
        is_valid, error, normalized = validators.validate_sequence(
            v, max_length=MAX_SEQUENCE_LENGTH
        )
        if not is_valid:
            raise ValueError(error)
        return normalized

    @field_validator("probability", mode="before")
    @classmethod
    def validate_probability(cls, v):
        number = _require_number(v, "probability")
        if number < 0.0 or number > 1.0:
            raise ValueError("probability must be between 0 and 1")
        return number

    @field_validator("prediction", mode="before")
    @classmethod
    def validate_prediction(cls, v):
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError("prediction must be 0 or 1")
        return v

    @field_validator("is_aop", "is_out_of_domain", mode="before")
    @classmethod
    def validate_optional_bool(cls, v):
        if v is None:
            return None
        if not isinstance(v, bool):
            raise ValueError("Expected a boolean")
        return v

    @model_validator(mode="after")
    def validate_consistency(self) -> "ClaimItem":
        derived_prediction = 1 if self.probability > 0.5 else 0
        if self.prediction != derived_prediction:
            raise ValueError("prediction does not match probability threshold")
        derived_confidence = derive_confidence(self.probability)
        if self.confidence is None:
            self.confidence = derived_confidence
        elif self.confidence != derived_confidence:
            raise ValueError("confidence does not match probability")
        derived_is_aop = self.prediction == 1
        if self.is_aop is None:
            self.is_aop = derived_is_aop
        elif self.is_aop != derived_is_aop:
            raise ValueError("is_aop does not match prediction")
        derived_ood = len(self.sequence) > 30
        if self.is_out_of_domain is None:
            self.is_out_of_domain = derived_ood
        elif self.is_out_of_domain != derived_ood:
            raise ValueError("is_out_of_domain does not match sequence length")
        return self


class ClaimRun(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    client_claim_id: str
    mode: Optional[Literal["single", "batch", "sliding_window"]] = None
    title: Optional[str] = None
    threshold: float = 0.5
    model_version: Optional[str] = None
    items: List[ClaimItem] = Field(
        ..., min_length=1, max_length=MAX_CLAIM_ITEMS
    )

    @field_validator("client_claim_id", mode="before")
    @classmethod
    def validate_client_claim_id(cls, v):
        if not isinstance(v, str):
            raise ValueError("client_claim_id must be a string")
        stripped = v.strip()
        if not 1 <= len(stripped) <= 128:
            raise ValueError("client_claim_id must be between 1 and 128 characters")
        return stripped

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, v):
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("Title must be a string")
        stripped = v.strip()
        if not stripped:
            return None
        if len(stripped) > MAX_TITLE_LENGTH:
            raise ValueError(
                f"Title must be at most {MAX_TITLE_LENGTH} characters"
            )
        return stripped

    @field_validator("threshold", mode="before")
    @classmethod
    def validate_threshold(cls, v):
        number = _require_number(v, "threshold")
        if number < 0.0 or number > 1.0:
            raise ValueError("threshold must be between 0 and 1")
        return number

    @field_validator("model_version", mode="before")
    @classmethod
    def validate_model_version(cls, v):
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("model_version must be a string")
        stripped = v.strip()
        if not stripped:
            return None
        if len(stripped) > 32:
            raise ValueError("model_version must be at most 32 characters")
        return stripped

    @model_validator(mode="after")
    def finalize_defaults(self) -> "ClaimRun":
        for index, item in enumerate(self.items):
            if item.seq_index is None:
                item.seq_index = index
            elif item.seq_index != index:
                raise ValueError("seq_index must match the item position")
        count = len(self.items)
        if self.mode is None:
            self.mode = "single" if count == 1 else "batch"
        if self.title is None:
            if self.mode == "single":
                self.title = "Single prediction"
            elif self.mode == "batch":
                self.title = f"Batch {count} peptides"
            else:
                self.title = "Sliding window"
        if self.model_version is None:
            self.model_version = "unknown"
        return self


class ClaimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    runs: List[ClaimRun] = Field(..., min_length=1, max_length=MAX_CLAIM_RUNS)

    @model_validator(mode="after")
    def reject_duplicate_claim_ids(self) -> "ClaimRequest":
        seen = set()
        for run in self.runs:
            if run.client_claim_id in seen:
                raise ValueError("Duplicate client_claim_id in claim request")
            seen.add(run.client_claim_id)
        return self


class ClaimRunResult(BaseModel):
    client_claim_id: str
    run_id: str
    status: Literal["created", "existing"]


class ClaimResponse(BaseModel):
    received: int
    created: int
    skipped: int
    runs: List[ClaimRunResult]


class BookmarkCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sequence: str
    note: Optional[str] = Field(default=None, max_length=1000)
    wet_lab_label: Optional[
        Literal["confirmed_aop", "confirmed_non_aop", "unknown"]
    ] = None

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, v: str) -> str:
        is_valid, error, normalized = validators.validate_sequence(
            v, max_length=MAX_SEQUENCE_LENGTH
        )
        if not is_valid:
            raise ValueError(error)
        return normalized


class BookmarkOut(BaseModel):
    id: str
    sequence: str
    note: Optional[str] = None
    wet_lab_label: Optional[str] = None
    created_at: str


class BookmarkListResponse(BaseModel):
    items: List[BookmarkOut]
    total: int
