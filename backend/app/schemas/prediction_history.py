"""Pydantic v2 schemas for PHI-free Prediction History and Model Metadata APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class PredictionHistoryRecord(BaseModel):
    """Sanitized server-side prediction history summary (zero raw PHI or note text)."""

    record_id: str
    assessment_group_id: str | None = None
    recorded_at_utc: datetime
    prediction_created_at_utc: datetime | None = None
    assessment_index_time_utc: datetime | None = None
    user_id: int | None = None
    user_role: str | None = None
    request_type: str
    endpoint: str
    endpoints_summary: dict[str, float] | None = None
    p_gbm: float | None = Field(default=None, ge=0.0, le=1.0)
    p_text: float | None = Field(default=None, ge=0.0, le=1.0)
    late_fusion_raw_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    calibrated_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str = "6.1.0"
    preprocessing_version: str = "5C.1.0"
    feature_schema_hash: str | None = None
    is_synthetic: bool = True
    missing_warnings_count: int = 0
    eligible_candidate_count: int | None = None
    flagged_candidate_count: int | None = None
    unresolved_candidate_count: int | None = None
    clinical_notice: str


class PredictionHistoryListResponse(BaseModel):
    """Paginated response for anonymized prediction history."""

    items: list[PredictionHistoryRecord]
    total: int
    limit: int
    offset: int
    is_synthetic: bool = True


class ModelMetadataResponse(BaseModel):
    """Traceable model, preprocessing, calibration, and limitations response."""

    registry_loaded_at_utc: datetime
    is_synthetic: bool = True
    clinical_disclaimer: str
    branch_a: dict[str, Any]
    branch_b: dict[str, Any]
