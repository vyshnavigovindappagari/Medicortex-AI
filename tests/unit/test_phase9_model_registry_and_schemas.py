"""Unit tests for Phase 9 ModelRegistry caching, clinical schemas, and rate limiting."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException
from pydantic import ValidationError
import pytest

from backend.app.core.rate_limit import SlidingWindowRateLimiter
from backend.app.schemas.clinical_support import (
    ClinicalMeasurementInput,
    HistoricalMedicationInput,
    PatientClinicalInput,
    PreIndexDiagnosisInput,
)
from backend.app.services.clinical_ml_service import _enforce_endpoint_leakage_rules
from backend.app.services.exceptions import DomainValidationError
from backend.app.services.model_registry import get_model_registry


def test_patient_schema_temporal_leakage_and_age_validation() -> None:
    admit = datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc)
    idx_time = datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc)

    valid = PatientClinicalInput(
        age_at_admission=65.0,
        gender="F",
        admission_time=admit,
        prediction_index_time=idx_time,
        timestamped_measurements=[
            ClinicalMeasurementInput(
                name="heart_rate",
                value=88.0,
                charttime=datetime(2025, 1, 2, 7, 30, tzinfo=timezone.utc),
            )
        ],
        pre_index_diagnoses=[
            PreIndexDiagnosisInput(
                icd_code="4019",
                recorded_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
            )
        ],
    )
    assert valid.age_at_admission == 65.0

    # Reject underage patient (<18)
    with pytest.raises(ValidationError):
        PatientClinicalInput(age_at_admission=16.0)

    # Reject post-index clinical measurement (>= prediction_index_time)
    with pytest.raises(ValidationError, match="Temporal leakage"):
        PatientClinicalInput(
            admission_time=admit,
            prediction_index_time=idx_time,
            timestamped_measurements=[
                ClinicalMeasurementInput(name="heart_rate", value=90.0, charttime=idx_time)
            ],
        )

    # Reject post-index medication
    with pytest.raises(ValidationError, match="Temporal leakage"):
        PatientClinicalInput(
            admission_time=admit,
            prediction_index_time=idx_time,
            historical_medications=[
                HistoricalMedicationInput(ingredient_id=1, starttime=idx_time)
            ],
        )

    # Reject discharge summary on mortality endpoint and billing codes
    disch_patient = PatientClinicalInput(
        clinical_note_text="Discharge summary text.",
        note_is_discharge_summary=True,
    )
    with pytest.raises(DomainValidationError, match="discharge summaries"):
        _enforce_endpoint_leakage_rules(disch_patient, endpoint="mortality")

    billing_patient = PatientClinicalInput(
        pre_index_diagnoses=[PreIndexDiagnosisInput(icd_code="4280", is_billing_code=True)]
    )
    with pytest.raises(DomainValidationError, match="billing diagnosis"):
        _enforce_endpoint_leakage_rules(billing_patient, endpoint="readmission_30d")


def test_model_registry_singleton_caching_without_reloading(
    isolated_ml_workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.core.config import settings
    from backend.app.services import model_registry as registry_mod

    monkeypatch.setattr(settings, "ML_ARTIFACTS_DIR", str(isolated_ml_workspace["ml_artifacts_dir"]))
    monkeypatch.setattr(registry_mod, "_DEFAULT_REGISTRY", None)

    reg = get_model_registry()
    assert reg is get_model_registry()

    b1 = reg.get_branch_a("mortality")
    b2 = reg.get_branch_a("mortality")
    assert b1 is b2

    g1 = reg.get_branch_b()
    g2 = reg.get_branch_b()
    assert g1 is g2

    status = reg.status()
    assert status["is_synthetic"] is True
    assert status["branch_a"]["mortality"]["loaded_in_memory"] is True
    assert status["branch_b"]["loaded_in_memory"] is True


def test_sliding_window_rate_limiter_enforces_429_and_resets() -> None:
    limiter = SlidingWindowRateLimiter()
    limiter.check("client_1", max_requests=2, window_seconds=60)
    limiter.check("client_1", max_requests=2, window_seconds=60)
    with pytest.raises(HTTPException) as exc_info:
        limiter.check("client_1", max_requests=2, window_seconds=60)
    assert exc_info.value.status_code == 429

    limiter.reset()
    limiter.check("client_1", max_requests=2, window_seconds=60)
