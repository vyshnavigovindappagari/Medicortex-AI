"""Pydantic v2 schemas for ehr.clinical_notes."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ClinicalNoteCreate(BaseModel):
    """Payload to create a clinical note."""

    model_config = ConfigDict(extra="forbid")

    hadm_id: int
    category: str = Field(min_length=1, max_length=64)
    charttime: datetime
    raw_text: str = Field(min_length=1)
    cleaned_text: str | None = None
    is_discharge_summary: bool = False


class ClinicalNoteUpdate(BaseModel):
    """Payload to update a clinical note."""

    model_config = ConfigDict(extra="forbid")

    category: str | None = Field(default=None, min_length=1, max_length=64)
    cleaned_text: str | None = None
    is_discharge_summary: bool | None = None


class ClinicalNoteRead(BaseModel):
    """Serialized clinical note record."""

    model_config = ConfigDict(from_attributes=True)

    note_id: int
    hadm_id: int
    category: str
    charttime: datetime
    raw_text: str
    cleaned_text: str | None
    is_discharge_summary: bool
