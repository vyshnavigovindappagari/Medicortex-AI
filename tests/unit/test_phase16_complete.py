"""Phase 16.2-16.7 unit & ASGI tests covering clarity, feature terminology, RAG cleanup, and history."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from backend.app.api.deps import get_current_active_user, require_authenticated
from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models.user import User, UserRole
from backend.app.schemas.clinical_support import (
    HistoricalMedicationInput,
    PatientClinicalInput,
    PreIndexDiagnosisInput,
)
from backend.app.services import model_registry as registry_mod
from backend.app.services.model_registry import ModelRegistry
from backend.app.services.prediction_history_service import list_prediction_history
from ml.explainability.narrative import (
    build_candidate_recommendation_and_safety_details,
    build_shap_narrative,
    describe_clinical_feature,
)
from ml.rag_knowledge import GroundedRagRetriever
from ml.rag_knowledge.retriever import sanitize_chunk_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_user(role: UserRole) -> User:
    return User(
        user_id=301 if role == UserRole.CLINICIAN else 302,
        username=f"p16_{role.value}",
        email=f"p16_{role.value}@example.org",
        full_name=f"Test {role.value}",
        hashed_password="x",
        role=role.value,
        is_active=True,
    )


def test_phase16_3_feature_terminology_dictionary_and_per_feature_explanations() -> None:
    assert describe_clinical_feature("heart_rate_last")["label"] == "Latest Heart Rate Measurement (bpm)"
    assert describe_clinical_feature("spo2_max")["label"] == "Maximum Oxygen Saturation (%)"
    assert describe_clinical_feature("creatinine_last")["label"] == "Latest Creatinine Measurement (mg/dL)"
    assert describe_clinical_feature("systolic_bp_last")["label"] == "Latest Systolic Blood Pressure (mmHg)"
    assert "Chronic Kidney Disease" in describe_clinical_feature("dx_has_ckd")["label"]
    assert describe_clinical_feature("custom_lab_metric")["label"] == "Custom Lab Metric"

    narr = build_shap_narrative(
        endpoint="mortality",
        predicted_p_gbm=0.45,
        shap_base_value=-0.10,
        top_contributing_features=[
            {"feature_name": "spo2_max", "shap_value": -0.15, "standardized_feature_value": 0.8},
            {"feature_name": "creatinine_last", "shap_value": 0.30, "standardized_feature_value": 1.4},
        ],
    )
    assert narr["available"] is True
    assert "Latest Creatinine Measurement" in narr["summary"]
    assert len(narr["feature_explanations"]) == 2
    crea_exp = next(x for x in narr["feature_explanations"] if x["feature_name"] == "creatinine_last")
    assert crea_exp["readable_label"] == "Latest Creatinine Measurement (mg/dL)"
    assert "independent clinical causation" in crea_exp["limitation"].lower()


def test_phase16_2_medication_explanation_clarity_and_status() -> None:
    eligible_details = build_candidate_recommendation_and_safety_details(
        verdict={
            "candidate_ingredient_id": 4,
            "candidate_ingredient_name": "synth_lisinopril",
            "candidate_rank": 1,
            "model_score": 1.42,
            "rule_identifiers": [],
            "interacting_ingredients": [],
            "explanation": [],
            "missing_clinical_information": [],
            "final_eligibility_decision": "eligible",
            "rule_source": "synthetic_reference_csv",
            "is_synthetic_rules": True,
        },
        graph_drivers={
            "matched_diag_med_links": [{"icd_code": "4019", "target_ingredient_id": 4}],
            "matched_diagnoses": ["4019"],
            "matched_historical_medications": [],
            "unmapped_diagnoses": [],
        },
        ranking_performed=True,
    )
    assert eligible_details["explanation_status"] == "available"
    assert "not a probability of treatment success" in eligible_details["ranking_explanation"].lower()
    assert "not proof of clinical safety" in eligible_details["safety_explanation_summary"].lower()

    baseline_details = build_candidate_recommendation_and_safety_details(
        verdict={
            "candidate_ingredient_id": 4,
            "candidate_ingredient_name": "synth_lisinopril",
            "candidate_rank": 1,
            "model_score": 0.55,
            "rule_identifiers": [],
            "interacting_ingredients": [],
            "explanation": [],
            "missing_clinical_information": [],
            "final_eligibility_decision": "eligible",
            "rule_source": "postgresql_safety_orm",
            "is_synthetic_rules": False,
        },
        graph_drivers=None,
        ranking_performed=True,
    )
    assert baseline_details["explanation_status"] == "baseline_embedding_only"


def test_phase16_4_rag_cleans_markdown_artifacts_and_preserves_guardrails() -> None:
    cleaned = sanitize_chunk_text("## **Temporal Controls** `charttime` | strict\n- rule one")
    assert "##" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned

    retriever = GroundedRagRetriever(PROJECT_ROOT, min_similarity=0.08)
    res = retriever.query("How does MediCortex AI prevent temporal leakage and patient overlap?")
    assert res.grounded is True
    assert "##" not in res.answer
    assert "**" not in res.answer


def test_phase16_6_and_16_7_unified_history_dedup_timestamps_and_e2e_workflow(
    isolated_ml_workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "ML_ARTIFACTS_DIR", str(isolated_ml_workspace["ml_artifacts_dir"]))
    monkeypatch.setattr(registry_mod, "_DEFAULT_REGISTRY", None)
    registry = ModelRegistry(ml_artifacts_dir=isolated_ml_workspace["ml_artifacts_dir"])

    db_mock = MagicMock()
    db_mock.execute.return_value.scalar_one.return_value = 0

    admit = datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc)
    idx_time = datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc)
    patient = PatientClinicalInput(
        age_at_admission=68.0,
        gender="F",
        admission_time=admit,
        prediction_index_time=idx_time,
        vitals_and_labs={"creatinine": 1.3, "heart_rate": 90.0},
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
        clinical_note_text="Patient reports mild dyspnea and stable vitals.",
    )

    client = TestClient(app)

    # RBAC check: Researcher cannot create users via /api/v1/users
    app.dependency_overrides[get_current_active_user] = lambda: _make_user(UserRole.RESEARCHER)
    app.dependency_overrides[require_authenticated] = lambda: _make_user(UserRole.RESEARCHER)
    app.dependency_overrides[get_db] = lambda: db_mock
    app.dependency_overrides[registry_mod.get_model_registry] = lambda: registry
    try:
        forbidden = client.post(
            "/api/v1/users",
            json={
                "username": "bad_create",
                "email": "bad@example.org",
                "full_name": "Bad",
                "password": "Password123!",
                "role": "clinician",
            },
        )
        assert forbidden.status_code == 403
    finally:
        app.dependency_overrides.clear()

    # End-to-end Clinician assessment + unified CDSS history deduplication
    app.dependency_overrides[require_authenticated] = lambda: _make_user(UserRole.CLINICIAN)
    app.dependency_overrides[get_db] = lambda: db_mock
    app.dependency_overrides[registry_mod.get_model_registry] = lambda: registry
    try:
        before_total = list_prediction_history(limit=200).total

        assess_resp = client.post(
            "/api/v1/decision-support/assess",
            json={
                "risk_task": "both",
                "top_k_medications": 3,
                "shap_top_k": 5,
                "ig_n_steps": 4,
                "gnn_epochs": 6,
                "rule_source_mode": "auto",
                "patient": patient.model_dump(mode="json"),
            },
        )
        assert assess_resp.status_code == 200

        # Calling /api/v1/xai/unified must NOT insert duplicate assessment history entries
        xai_unified_resp = client.post(
            "/api/v1/xai/unified",
            json={
                "risk_task": "both",
                "top_k_medications": 3,
                "shap_top_k": 5,
                "ig_n_steps": 4,
                "gnn_epochs": 6,
                "rule_source_mode": "auto",
                "patient": patient.model_dump(mode="json"),
            },
        )
        assert xai_unified_resp.status_code == 200

        hist = list_prediction_history(limit=20)
        assert hist.total == before_total + 1
        rec = hist.items[0]
        assert rec.request_type == "unified_cdss"
        assert rec.endpoints_summary is not None
        assert set(rec.endpoints_summary.keys()) == {"mortality", "readmission_30d"}
        assert rec.recorded_at_utc.tzinfo is not None
        assert rec.prediction_created_at_utc is not None
        assert rec.assessment_index_time_utc == idx_time
    finally:
        app.dependency_overrides.clear()
