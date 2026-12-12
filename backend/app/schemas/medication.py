"""Pydantic v2 schemas for ehr.medications."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MedicationCreate(BaseModel):
    """Payload to record a medication prescription."""

    model_config = ConfigDict(extra="forbid")

    hadm_id: int
    drug_raw: str = Field(min_length=1, max_length=255)
    ingredient_id: int | None = None
    dose: str | None = Field(default=None, max_length=128)
    route: str | None = Field(default=None, max_length=64)
    starttime: datetime
    stoptime: datetime | None = None
    is_historical: bool = False

    @model_validator(mode="after")
    def validate_times(self) -> "MedicationCreate":
        if self.stoptime is not None and self.stoptime < self.starttime:
            raise ValueError("stoptime cannot precede starttime.")
        return self


class MedicationUpdate(BaseModel):
    """Payload to update a medication prescription."""

    model_config = ConfigDict(extra="forbid")

    ingredient_id: int | None = None
    dose: str | None = Field(default=None, max_length=128)
    route: str | None = Field(default=None, max_length=64)
    stoptime: datetime | None = None
    is_historical: bool | None = None


class MedicationRead(BaseModel):
    """Serialized medication prescription."""

    model_config = ConfigDict(from_attributes=True)

    med_id: int
    hadm_id: int
    drug_raw: str
    ingredient_id: int | None
    dose: str | None
    route: str | None
    starttime: datetime
    stoptime: datetime | None
    is_historical: bool
