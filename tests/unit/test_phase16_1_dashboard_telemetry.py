"""Phase 16.1 unit & ASGI tests for live Dashboard telemetry, safety status, and history logging."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import OperationalError

from backend.app.api.deps import require_authenticated
from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models.user import User, UserRole
from backend.app.schemas.clinical_support import (
    HistoricalMedicationInput,
    PatientClinicalInput,
    PreIndexDiagnosisInput,
)
from backend.app.services import model_registry as registry_mod
from backend.app.services.clinical_ml_service import get_safety_rule_status
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.prediction_history_service import list_prediction_history


def _clinician_user() -> User:
    return User(
        user_id=201,
        username="dash_clinician",
        email="dash@example.org",
        full_name="Dr. Dashboard",
        hashed_password="x",
        role=UserRole.CLINICIAN.value,
        is_active=True,
    )


def test_safety_rule_status_handles_empty_db_seeded_db_and_disconnected_db() -> None:
    # 1. Connected DB with 0 seeded rows -> reports db_connected=True, 0 DB counts, and active synthetic fixtures
    db_empty = MagicMock()
    db_empty.execute.return_value.scalar_one.side_effect = [0, 0, 0]
    res_empty = get_safety_rule_status(db_empty)
    assert res_empty["db_connected"] is True
    assert res_empty["db_ddi_rule_count"] == 0
    assert res_empty["db_contraindication_rule_count"] == 0
    assert res_empty["active_rule_source"] == "synthetic_reference_csv"
    assert res_empty["is_synthetic_rules"] is True
    assert res_empty["available"] is True
    assert res_empty["active_ddi_rule_count"] > 0

    # 2. Connected DB with seeded rules -> reports postgresql_safety_orm
    db_seeded = MagicMock()
    db_seeded.execute.return_value.scalar_one.side_effect = [10, 4, 3]
    res_seeded = get_safety_rule_status(db_seeded)
    assert res_seeded["db_connected"] is True
    assert res_seeded["active_rule_source"] == "postgresql_safety_orm"
    assert res_seeded["is_synthetic_rules"] is False
    assert res_seeded["active_ingredient_count"] == 10
    assert res_seeded["active_ddi_rule_count"] == 4
    assert res_seeded["active_contraindication_rule_count"] == 3

    # 3. Disconnected DB -> reports db_connected=False, db_*_count=None without crashing
    db_down = MagicMock()
    db_down.execute.side_effect = OperationalError("SELECT 1", {}, Exception("conn refused"))
    res_down = get_safety_rule_status(db_down)
    assert res_down["db_connected"] is False
    assert res_down["db_ingredient_count"] is None
    assert res_down["db_ddi_rule_count"] is None
    assert res_down["db_error"] == "OperationalError"
    assert res_down["available"] is True
    assert res_down["active_rule_source"] == "synthetic_reference_csv"


def test_dashboard_telemetry_apis_and_medication_history_persistence(
    isolated_ml_workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "ML_ARTIFACTS_DIR", str(isolated_ml_workspace["ml_artifacts_dir"]))
    monkeypatch.setattr(registry_mod, "_DEFAULT_REGISTRY", None)
    registry = ModelRegistry(ml_artifacts_dir=isolated_ml_workspace["ml_artifacts_dir"])

    db_mock = MagicMock()
    db_mock.execute.return_value.scalar_one.return_value = 0

    client = TestClient(app)

    # RBAC check: /api/v1/safety/status requires authentication
    app.dependency_overrides.clear()
    unauth = client.get("/api/v1/safety/status")
    assert unauth.status_code in (401, 403)

    app.dependency_overrides[require_authenticated] = _clinician_user
    app.dependency_overrides[get_db] = lambda: db_mock
    app.dependency_overrides[registry_mod.get_model_registry] = lambda: registry
    try:
        before_total = list_prediction_history(limit=200).total

        status_resp = client.get("/api/v1/safety/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["available"] is True
        assert status_json["active_rule_source"] == "synthetic_reference_csv"

        patient = PatientClinicalInput(
            age_at_admission=65.0,
            gender="F",
            admission_time=datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc),
            prediction_index_time=datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc),
            vitals_and_labs={"creatinine": 1.8},
            pre_index_diagnoses=[
                PreIndexDiagnosisInput(
                    icd_code="4019",
                    recorded_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
                )
            ],
            historical_medications=[
                HistoricalMedicationInput(
                    ingredient_id=1,
                    drug_name="synth_warfarin",
                    starttime=datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc),
                )
            ],
            known_allergy_classes=[],
        )

        rec_resp = client.post(
            "/api/v1/cdss/medications/recommend",
            json={"patient": patient.model_dump(mode="json"), "top_k": 4, "rule_source_mode": "auto"},
        )
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()

        scr_resp = client.post(
            "/api/v1/cdss/safety/screen",
            json={
                "candidate_ingredient_ids": [2, 6],
                "rule_source_mode": "auto",
                "patient": patient.model_copy(update={"vitals_and_labs": {}}).model_dump(mode="json"),
            },
        )
        assert scr_resp.status_code == 200

        after = list_prediction_history(limit=20)
        assert after.total == before_total + 2
        latest_types = {item.request_type for item in after.items[:2]}
        assert latest_types == {"medication_recommendation", "safety_screening"}

        rec_hist = next(i for i in after.items[:2] if i.request_type == "medication_recommendation")
        assert rec_hist.eligible_candidate_count == len(rec_data["eligible_candidates"])
        assert rec_hist.flagged_candidate_count == len(rec_data["flagged_candidates"])
        assert rec_hist.unresolved_candidate_count == len(rec_data["unresolved_candidates"])
    finally:
        app.dependency_overrides.clear()
