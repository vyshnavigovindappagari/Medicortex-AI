"""Unit and FastAPI ASGI tests for Phase 15 XAI narratives and enhanced Medication CDSS."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
import torch

from backend.app.core.database import get_db
from backend.app.main import app
from backend.app.models.user import User, UserRole
from backend.app.schemas.clinical_support import (
    EndpointRiskOutput,
    HistoricalMedicationInput,
    PatientClinicalInput,
    PreIndexDiagnosisInput,
)
from backend.app.api.deps import require_authenticated
from backend.app.services import clinical_ml_service
from backend.app.services.model_registry import ModelRegistry
from ml.branch_b_medication.graphsage_bpr import extract_candidate_graph_drivers
from ml.explainability.narrative import (
    NO_AUTONOMOUS_PRESCRIBING_NOTICE,
    build_candidate_recommendation_and_safety_details,
    build_clinician_review_summary,
    build_gnn_narrative,
    build_integrated_gradients_narrative,
    build_late_fusion_explanation,
    build_shap_narrative,
    build_unified_xai_narrative,
)


def _mock_empty_db_session() -> MagicMock:
    db = MagicMock()
    db.execute.return_value.scalar_one.return_value = 0
    return db


def test_a1_shap_narrative_and_unavailable_handling() -> None:
    res = build_shap_narrative(
        endpoint="mortality",
        predicted_p_gbm=0.42,
        shap_base_value=-0.15,
        top_contributing_features=[
            {"feature_name": "creatinine_max", "shap_value": 0.28, "standardized_feature_value": 1.6},
            {"feature_name": "spo2_mean", "shap_value": -0.11, "standardized_feature_value": 0.9},
        ],
    )
    assert res["available"] is True
    assert "42.0%" in res["summary"]
    assert "Maximum Creatinine Measurement (mg/dL) (+0.280)" in res["summary"]
    assert "Average Oxygen Saturation (%) (-0.110)" in res["summary"]
    assert "must not be interpreted as clinical causation" in res["summary"].lower()
    assert len(res["positive_drivers"]) == 1
    assert len(res["negative_drivers"]) == 1

    unavail = build_shap_narrative(
        endpoint="readmission_30d",
        predicted_p_gbm=None,
        shap_base_value=None,
        top_contributing_features=[],
    )
    assert unavail["available"] is False
    assert unavail["summary"].startswith("Explanation unavailable:")


def test_a2_integrated_gradients_narrative_and_no_note_fallback() -> None:
    res = build_integrated_gradients_narrative(
        endpoint="mortality",
        status="attributed",
        predicted_p_text=0.37,
        top_attributed_tokens=[
            {"token": "dyspnea", "attribution": 0.19},
            {"token": "stable", "attribution": -0.09},
        ],
        convergence_delta=0.00041,
    )
    assert res["available"] is True
    assert "37.0%" in res["summary"]
    assert "'dyspnea' (+0.190)" in res["summary"]
    assert "'stable' (-0.090)" in res["summary"]
    assert "redacted and omitted for privacy" in res["summary"]

    missing = build_integrated_gradients_narrative(
        endpoint="mortality",
        status="no_eligible_clinical_notes",
        predicted_p_text=None,
        top_attributed_tokens=[],
        convergence_delta=None,
    )
    assert missing["available"] is False
    assert missing["summary"].startswith("Explanation unavailable:")
    assert "clinical note" in missing["summary"].lower()


def test_a3_late_fusion_explanation_distinguishes_raw_and_calibrated() -> None:
    with_text = build_late_fusion_explanation(
        endpoint="mortality",
        p_gbm=0.45,
        p_text=0.31,
        late_fusion_raw_prob=0.42,
        calibrated_probability=0.36,
        calibration_method="isotonic",
        calibration_status="fitted_on_validation",
        missing_note_fallback_used=False,
    )
    assert with_text["text_branch_active"] is True
    assert with_text["dominant_signal"] == "structured_dominant"
    assert "45.0%" in with_text["summary"]
    assert "31.0%" in with_text["summary"]
    assert "42.0%" in with_text["summary"]
    assert "36.0%" in with_text["summary"]
    assert "isotonic" in with_text["summary"]
    assert "should not be conflated" in with_text["calibration_distinction_note"].lower()

    no_text = build_late_fusion_explanation(
        endpoint="readmission_30d",
        p_gbm=0.52,
        p_text=None,
        late_fusion_raw_prob=0.49,
        calibrated_probability=0.47,
        calibration_method="platt",
        calibration_status="fitted_on_validation",
        missing_note_fallback_used=True,
    )
    assert no_text["text_branch_active"] is False
    assert no_text["dominant_signal"] == "structured_only_missing_note_fallback"
    assert "zero text embedding fallback" in no_text["summary"].lower()


def test_a4_a5_gnn_and_unified_narrative_preserve_separation() -> None:
    gnn = build_gnn_narrative(
        target_ingredient_name="synth_warfarin",
        target_ingredient_id=1,
        bpr_score=1.234,
        top_graph_relationships=[
            {
                "edge_type": ["patient", "has_diagnosis", "diagnosis"],
                "source": "patient",
                "target": "diagnosis:42731",
                "importance": 0.88,
            }
        ],
        patient_feature_importances=[{"feature_name": "age_scaled", "importance": 0.71}],
        safety_rules={"final_eligibility_decision": "flagged_excluded_severe", "overridden_by_xai": False},
        top_edge_deletion_abs_delta=0.22,
    )
    assert gnn["available"] is True
    assert "synth_warfarin" in gnn["summary"]
    assert "diagnosis:42731" in gnn["summary"]
    assert "cannot be overridden" in gnn["summary"].lower()

    gnn_empty = build_gnn_narrative(
        target_ingredient_name="synth_warfarin",
        target_ingredient_id=1,
        bpr_score=0.1,
        top_graph_relationships=[],
        patient_feature_importances=[],
    )
    assert gnn_empty["available"] is False
    assert gnn_empty["summary"].startswith("Explanation unavailable:")

    unified = build_unified_xai_narrative(
        risk_assessment={
            "mortality": {
                "p_gbm": 0.4,
                "p_text": 0.35,
                "late_fusion_raw_prob": 0.39,
                "calibrated_probability": 0.37,
                "calibration_method": "isotonic",
                "calibration_status": "fitted_on_validation",
                "missing_note_fallback_used": False,
            }
        },
        risk_xai={
            "mortality": {
                "structured_shap": {
                    "predicted_p_gbm": 0.4,
                    "shap_base_value": -0.1,
                    "top_contributing_features": [{"feature_name": "creatinine_max", "shap_value": 0.2}],
                },
                "clinical_note_integrated_gradients": {
                    "status": "attributed",
                    "predicted_p_text": 0.35,
                    "top_attributed_tokens": [{"token": "dyspnea", "attribution": 0.14}],
                    "convergence_delta": 0.001,
                },
            }
        },
        medication_candidates={
            "eligible_candidates": [{"candidate_ingredient_name": "synth_lisinopril"}],
            "flagged_candidates": [{"candidate_ingredient_name": "synth_aspirin"}],
            "unresolved_candidates": [],
        },
        medication_xai={
            "model_evidence": {
                "target_ingredient_name": "synth_lisinopril",
                "target_ingredient_id": 4,
                "original_bpr_score": 1.1,
                "top_graph_relationships": [
                    {"edge_type": "patient->diagnosis", "source": "patient", "target": "4019", "importance": 0.9}
                ],
                "patient_feature_importances": [{"feature_name": "age_scaled", "importance": 0.6}],
            },
            "safety_rules": {"final_eligibility_decision": "eligible"},
        },
        missing_information_warnings=["Missing potassium lab."],
        is_synthetic=True,
    )
    assert "37.0%" in unified["executive_summary"]
    assert "mortality" in unified["prediction_explanations_summary"]
    assert "1 eligible" in unified["medication_ranking_summary"]
    assert unified["synthetic_disclaimer"] is not None
    assert len(unified["most_influential_features"]) == 1
    assert len(unified["important_text_tokens"]) == 1
    assert len(unified["relevant_graph_relationships"]) == 1


def test_b1_b3_candidate_drivers_safety_details_and_review_summary() -> None:
    drivers = extract_candidate_graph_drivers(
        diagnoses_icd=["4019", "UNKNOWN_DX"],
        historical_ingredient_ids=[1],
        diagnosis_vocab={"<UNK>": 0, "4019": 1},
        medication_vocab={1: 0, 4: 1},
        medication_catalog=[
            {"ingredient_id": 1, "ingredient_name": "synth_warfarin"},
            {"ingredient_id": 4, "ingredient_name": "synth_lisinopril"},
        ],
        diag_med_edge_index=torch.tensor([[1], [1]], dtype=torch.long),
        target_ingredient_id=4,
    )
    assert drivers["matched_diagnoses"] == ["4019"]
    assert drivers["unmapped_diagnoses"] == ["UNKNOWN_DX"]
    assert drivers["matched_diag_med_links"] == [{"icd_code": "4019", "target_ingredient_id": 4}]

    details_flagged = build_candidate_recommendation_and_safety_details(
        verdict={
            "candidate_ingredient_id": 2,
            "candidate_ingredient_name": "synth_aspirin",
            "candidate_rank": 1,
            "model_score": 1.25,
            "rule_identifiers": ["DDI_1_2"],
            "interacting_ingredients": ["synth_warfarin"],
            "explanation": ["DDI (major) with synth_warfarin: bleeding risk."],
            "missing_clinical_information": [],
            "final_eligibility_decision": "flagged_excluded_severe",
            "rule_source": "synthetic_reference_fixtures",
            "is_synthetic_rules": True,
        },
        graph_drivers=drivers,
        ranking_performed=True,
    )
    assert details_flagged["ranking_evidence_available"] is True
    assert "4019" in details_flagged["ranking_explanation"]
    assert "DDI_1_2" in details_flagged["safety_explanation_summary"]
    assert "never overrides" in details_flagged["safety_explanation_summary"].lower()

    details_unranked = build_candidate_recommendation_and_safety_details(
        verdict={
            "candidate_ingredient_id": 6,
            "candidate_ingredient_name": "synth_metformin",
            "candidate_rank": 1,
            "model_score": None,
            "rule_identifiers": [],
            "interacting_ingredients": [],
            "explanation": [],
            "missing_clinical_information": ["creatinine"],
            "final_eligibility_decision": "unresolved",
            "rule_source": "synthetic_reference_fixtures",
            "is_synthetic_rules": True,
        },
        graph_drivers=None,
        ranking_performed=False,
    )
    assert details_unranked["ranking_evidence_available"] is False
    assert "Ranking explanation unavailable" in details_unranked["ranking_explanation"]
    assert "creatinine" in details_unranked["safety_explanation_summary"]

    review = build_clinician_review_summary(
        eligible_candidates=[],
        flagged_candidates=[{"candidate_ingredient_name": "synth_aspirin", **details_flagged}],
        unresolved_candidates=[{"candidate_ingredient_name": "synth_metformin", **details_unranked}],
        ranking_performed=True,
    )
    assert review["total_candidates_reviewed"] == 2
    assert review["eligible_count"] == 0
    assert review["no_autonomous_prescribing_notice"] == NO_AUTONOMOUS_PRESCRIBING_NOTICE


def test_phase15_cdss_services_and_fastapi_asgi_integration(
    isolated_ml_workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.core.config import settings
    from backend.app.services import model_registry as registry_mod

    monkeypatch.setattr(settings, "ML_ARTIFACTS_DIR", str(isolated_ml_workspace["ml_artifacts_dir"]))
    monkeypatch.setattr(registry_mod, "_DEFAULT_REGISTRY", None)

    registry = ModelRegistry(ml_artifacts_dir=isolated_ml_workspace["ml_artifacts_dir"])
    mock_db = _mock_empty_db_session()

    admit = datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc)
    idx_time = datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc)
    patient = PatientClinicalInput(
        age_at_admission=68.0,
        gender="F",
        admission_time=admit,
        prediction_index_time=idx_time,
        vitals_and_labs={"creatinine": 1.4, "heart_rate": 96.0},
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

    risk_resp = clinical_ml_service.predict_risk_endpoints(
        patient,
        task="mortality",
        include_clinical_note=True,
        registry=registry,
        record_history=False,
    )
    mort_out: EndpointRiskOutput = risk_resp.predictions["mortality"]
    assert mort_out.late_fusion_explanation is not None
    assert mort_out.late_fusion_explanation["text_branch_active"] is True
    assert mort_out.late_fusion_explanation["calibrated_probability"] == pytest.approx(
        mort_out.calibrated_probability
    )

    med_resp = clinical_ml_service.recommend_medications_with_safety(
        patient, top_k=4, rule_source_mode="auto", db=mock_db, registry=registry
    )
    assert med_resp.output_label == "Medication Candidates (For Clinician Review)"
    assert med_resp.clinician_review_summary["no_autonomous_prescribing_notice"] == NO_AUTONOMOUS_PRESCRIBING_NOTICE
    all_cands = med_resp.eligible_candidates + med_resp.flagged_candidates + med_resp.unresolved_candidates
    assert len(all_cands) >= 1
    assert all(c.ranking_explanation for c in all_cands)
    assert all(c.safety_explanation_summary for c in all_cands)

    # Verify FastAPI endpoints with Clinician auth dependency + isolated registry + mock DB
    clinician_user = User(
        user_id=99,
        username="phase15_clinician",
        email="phase15@example.org",
        full_name="Dr. Phase Fifteen",
        hashed_password="x",
        role=UserRole.CLINICIAN.value,
        is_active=True,
    )
    app.dependency_overrides[require_authenticated] = lambda: clinician_user
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[registry_mod.get_model_registry] = lambda: registry
    try:
        client = TestClient(app)
        r_shap = client.post(
            "/api/v1/xai/shap",
            json={"task": "mortality", "top_k_features": 5, "patient": patient.model_dump(mode="json")},
        )
        assert r_shap.status_code == 200
        assert r_shap.json()["narrative"]["available"] is True

        patient_no_note = patient.model_copy(update={"clinical_note_text": None})
        r_ig_missing = client.post(
            "/api/v1/xai/integrated-gradients",
            json={"task": "mortality", "n_steps": 4, "top_k_tokens": 5, "patient": patient_no_note.model_dump(mode="json")},
        )
        assert r_ig_missing.status_code == 200
        assert r_ig_missing.json()["narrative"]["available"] is False
        assert "Explanation unavailable" in r_ig_missing.json()["narrative"]["summary"]

        r_unified = client.post(
            "/api/v1/decision-support/assess",
            json={
                "risk_task": "mortality",
                "top_k_medications": 3,
                "shap_top_k": 5,
                "ig_n_steps": 4,
                "gnn_epochs": 6,
                "rule_source_mode": "auto",
                "patient": patient.model_dump(mode="json"),
            },
        )
        assert r_unified.status_code == 200
        body = r_unified.json()
        assert "unified_narrative_summary" in body
        assert "executive_summary" in body["unified_narrative_summary"]
        assert body["medication_candidates"]["clinician_review_summary"]["total_candidates_reviewed"] >= 1

        r_screen = client.post(
            "/api/v1/cdss/safety/screen",
            json={
                "candidate_ingredient_ids": [2],
                "rule_source_mode": "auto",
                "patient": patient.model_dump(mode="json"),
            },
        )
        assert r_screen.status_code == 200
        screen_data = r_screen.json()
        assert screen_data["flagged_candidates"][0]["ranking_explanation"].startswith(
            "Ranking explanation unavailable"
        )
        assert screen_data["clinician_review_summary"]["flagged_count"] == 1

        r_gnn = client.post(
            "/api/v1/xai/gnn-explainer",
            json={
                "target_ingredient_id": 2,
                "epochs": 6,
                "top_k_edges": 5,
                "rule_source_mode": "auto",
                "patient": patient.model_dump(mode="json"),
            },
        )
        assert r_gnn.status_code == 200
        gnn_body = r_gnn.json()
        assert gnn_body["safety_rules"]["overridden_by_xai"] is False
        assert gnn_body["narrative"]["available"] is True
    finally:
        app.dependency_overrides.clear()
