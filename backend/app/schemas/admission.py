"""Pydantic v2 schemas for ehr.admissions."""

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class AdmissionCreate(BaseModel):
    """Payload to create a hospital admission encounter."""

    model_config = ConfigDict(extra="forbid")

    subject_id: int
    admittime: datetime
    dischtime: datetime | None = None
    deathtime: datetime | None = None
    mortality_index_time: datetime | None = None
    mortality_label: Literal[0, 1] | None = None
    readmission_30d_label: Literal[0, 1] | None = None
    competing_death_flag: bool = False

    @model_validator(mode="after")
    def validate_temporal_and_labels(self) -> "AdmissionCreate":
        if self.mortality_index_time is None:
            self.mortality_index_time = self.admittime + timedelta(hours=24)
        if self.dischtime is not None and self.dischtime < self.admittime:
            raise ValueError("dischtime cannot precede admittime.")
        if self.deathtime is not None and self.deathtime < self.admittime:
            raise ValueError("deathtime cannot precede admittime.")
        if self.mortality_index_time < self.admittime:
            raise ValueError("mortality_index_time cannot precede admittime.")
        return self


class AdmissionUpdate(BaseModel):
    """Payload to update an admission encounter."""

    model_config = ConfigDict(extra="forbid")

    dischtime: datetime | None = None
    deathtime: datetime | None = None
    mortality_index_time: datetime | None = None
    mortality_label: Literal[0, 1] | None = None
    readmission_30d_label: Literal[0, 1] | None = None
    competing_death_flag: bool | None = None


class AdmissionRead(BaseModel):
    """Serialized hospital admission encounter."""

    model_config = ConfigDict(from_attributes=True)

    hadm_id: int
    subject_id: int
    admittime: datetime
    dischtime: datetime | None
    deathtime: datetime | None
    mortality_index_time: datetime
    mortality_label: int | None
    readmission_30d_label: int | None
    competing_death_flag: bool
    created_at: datetime
