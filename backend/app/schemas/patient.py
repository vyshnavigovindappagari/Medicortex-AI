"""Pydantic v2 schemas for ehr.patients."""

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SplitGroup = Literal["train", "val", "test"]


class PatientCreate(BaseModel):
    """Payload to create a patient record."""

    model_config = ConfigDict(extra="forbid")

    gender: str = Field(min_length=1, max_length=16)
    dob: date
    dod: date | None = None
    split_group: SplitGroup

    @model_validator(mode="after")
    def validate_dates(self) -> "PatientCreate":
        if self.dod is not None and self.dod < self.dob:
            raise ValueError("Date of death (dod) cannot precede date of birth (dob).")
        return self


class PatientUpdate(BaseModel):
    """Payload to update mutable patient attributes."""

    model_config = ConfigDict(extra="forbid")

    gender: str | None = Field(default=None, min_length=1, max_length=16)
    dob: date | None = None
    dod: date | None = None
    split_group: SplitGroup | None = None


class PatientRead(BaseModel):
    """Serialized patient record."""

    model_config = ConfigDict(from_attributes=True)

    subject_id: int
    gender: str
    dob: date
    dod: date | None
    split_group: SplitGroup
    created_at: datetime


class PatientClinicalContextRead(BaseModel):
    """Patient-scoped EHR pre-index clinical context hydrated on patient selection."""

    subject_id: int
    patient_key: str
    gender: str
    dob: date
    age_at_admission: float | None = None
    is_age_89_plus: bool = False
    hadm_id: int | None = None
    admission_time: datetime | None = None
    prediction_index_time: datetime | None = None
    vitals_and_labs: dict[str, float | None] = Field(default_factory=dict)
    timestamped_measurements: list[dict[str, Any]] = Field(default_factory=list)
    pre_index_diagnoses: list[dict[str, Any]] = Field(default_factory=list)
    historical_medications: list[dict[str, Any]] = Field(default_factory=list)
    active_ingredient_ids: list[int] | None = None
    known_allergy_classes: list[str] | None = None
    clinical_note_available: bool = False
    clinical_note_charttime: datetime | None = None
    data_availability: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    clinical_notice: str
