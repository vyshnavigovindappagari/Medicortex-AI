"""Pydantic v2 schemas for ehr.diagnoses."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DiagnosisCreate(BaseModel):
    """Payload to record an ICD-9 diagnosis for an admission."""

    model_config = ConfigDict(extra="forbid")

    hadm_id: int
    icd9_code: str = Field(min_length=1, max_length=16)
    recorded_time: datetime | None = None
    is_billing_code: bool = False


class DiagnosisUpdate(BaseModel):
    """Payload to update a diagnosis record."""

    model_config = ConfigDict(extra="forbid")

    recorded_time: datetime | None = None
    is_billing_code: bool | None = None


class DiagnosisRead(BaseModel):
    """Serialized diagnosis record."""

    model_config = ConfigDict(from_attributes=True)

    diag_id: int
    hadm_id: int
    icd9_code: str
    recorded_time: datetime | None
    is_billing_code: bool
