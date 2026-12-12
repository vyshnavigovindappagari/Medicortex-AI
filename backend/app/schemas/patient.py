"""Pydantic v2 schemas for ehr.patients."""

from datetime import date, datetime
from typing import Literal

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
