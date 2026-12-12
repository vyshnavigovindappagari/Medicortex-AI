"""Pydantic v2 schemas for ehr.clinical_measurements."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ClinicalMeasurementCreate(BaseModel):
    """Payload to record a chart vital or laboratory measurement."""

    model_config = ConfigDict(extra="forbid")

    hadm_id: int
    itemid: int = Field(ge=1)
    category: str = Field(min_length=1, max_length=64)
    charttime: datetime
    valuenum: float | None = None
    standardized_value: float | None = None
    unit: str | None = Field(default=None, max_length=32)
    is_out_of_range: bool = False
    is_missing_flag: bool = False


class ClinicalMeasurementUpdate(BaseModel):
    """Payload to update a clinical measurement."""

    model_config = ConfigDict(extra="forbid")

    valuenum: float | None = None
    standardized_value: float | None = None
    unit: str | None = Field(default=None, max_length=32)
    is_out_of_range: bool | None = None
    is_missing_flag: bool | None = None


class ClinicalMeasurementRead(BaseModel):
    """Serialized clinical measurement record."""

    model_config = ConfigDict(from_attributes=True)

    measurement_id: int
    hadm_id: int
    itemid: int
    category: str
    charttime: datetime
    valuenum: float | None
    standardized_value: float | None
    unit: str | None
    is_out_of_range: bool
    is_missing_flag: bool
