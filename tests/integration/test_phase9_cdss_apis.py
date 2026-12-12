"""Integration tests for Phase 9 FastAPI CDSS, ML, Safety, XAI, and Security APIs."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.database import engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.safety import ContraindicationRule, DdiRule, DrugIngredient
from backend.app.models.user import User, UserRole

TEST_JWT_SECRET = "phase9-integration-test-jwt-secret-key-32-bytes"


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture()
def db_session(monkeypatch: pytest.MonkeyPatch) -> Generator[Session, None, None]:
    """Isolated PostgreSQL savepoint session + clean rate limiter."""
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", 60)
    rate_limiter.reset()

    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session
    finally:
        app.dependency_overrides.clear()
        rate_limiter.reset()
        session.close()
        outer_tx.rollback()
        connection.close()


def _create_user_headers(
    session: Session,
    username: str,
    role: UserRole = UserRole.CLINICIAN,
    is_active: bool = True,
) -> dict[str, str]:
    user = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=f"Test {username}",
        hashed_password=hash_password("StrongPass!123"),
        role=role.value,
        is_active=is_active,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    tok = create_access_token(subject=user.user_id, role=user.role)
    return {"Authorization": f"Bearer {tok}"}


def _sample_patient_payload() -> dict:
    return {
        "age_at_admission": 68.0,
        "gender": "F",
        "is_age_89_plus": False,
        "has_icu_stay": True,
        "icu_stay_count": 1,
        "vitals_and_labs": {
            "heart_rate": 96.0,
            "systolic_bp": 118.0,
            "creatinine": 1.1,
            "inr": 2.2,
        },
        "pre_index_diagnoses": [{"icd_code": "4019"}, {"icd_code": "42731"}],
        "historical_medications": [{"ingredient_id": 1, "drug_name": "SynthWarfarin 5mg", "is_historical": True}],
        "active_ingredient_ids": [1],
        "known_allergy_classes": [],
        "candidate_dose_mg": 500.0,
        "candidate_route": "PO",
        "clinical_note_text": "Patient 99988 admitted. Denies chest pain; no acute distress.",
    }


@pytest.mark.anyio
async def test_auth_failure_inactive_and_input_validation(db_session: Session) -> None:
    headers_inactive = _create_user_headers(db_session, "p9_inactive", UserRole.CLINICIAN, is_active=False)
    headers_ok = _create_user_headers(db_session, "p9_clinician", UserRole.CLINICIAN)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Unauthenticated -> 401
        r_unauth = await client.get("/api/v1/decision-support/models/status")
        assert r_unauth.status_code == 401

        # Expired token -> 401
        expired_tok = create_access_token(subject=999, role="clinician", expires_delta=timedelta(minutes=-5))
        r_exp = await client.get(
            "/api/v1/decision-support/models/status",
            headers={"Authorization": f"Bearer {expired_tok}"},
        )
        assert r_exp.status_code == 401

        # Inactive user -> 403
        r_inact = await client.post(
            "/api/v1/clinical-inputs/validate",
            headers=headers_inactive,
            json=_sample_patient_payload(),
        )
        assert r_inact.status_code == 403

        # Valid model status -> 200
        r_stat = await client.get(
            "/api/v1/decision-support/models/status",
            headers=headers_ok,
        )
        assert r_stat.status_code == 200
        assert r_stat.json()["is_synthetic"] is True

        # Valid clinical input validation -> 200
        r_val = await client.post(
            "/api/v1/clinical-inputs/validate",
            headers=headers_ok,
            json=_sample_patient_payload(),
        )
        assert r_val.status_code == 200
        body = r_val.json()
        assert body["valid"] is True
        assert body["leakage_checks_passed"] is True
        assert body["is_synthetic_model_context"] is True

        # Post-index temporal leakage -> 422
        admit = datetime(2025, 2, 1, 8, 0, tzinfo=timezone.utc)
        idx_t = datetime(2025, 2, 2, 8, 0, tzinfo=timezone.utc)
        bad_payload = _sample_patient_payload()
        bad_payload["admission_time"] = admit.isoformat()
        bad_payload["prediction_index_time"] = idx_t.isoformat()
        bad_payload["timestamped_measurements"] = [
            {"name": "heart_rate", "value": 110.0, "charttime": (idx_t + timedelta(hours=1)).isoformat()}
        ]
        r_leak = await client.post(
            "/api/v1/clinical-inputs/validate",
            headers=headers_ok,
            json=bad_payload,
        )
        assert r_leak.status_code == 422


@pytest.mark.anyio
async def test_risk_prediction_and_missing_note_and_invariance(db_session: Session) -> None:
    headers = _create_user_headers(db_session, "p9_risk_user", UserRole.RESEARCHER)
    payload = _sample_patient_payload()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Both endpoints calibrated prediction
        r_both = await client.post(
            "/api/v1/risk/predict",
            headers=headers,
            json={"task": "both", "include_clinical_note": True, "patient": payload},
        )
        assert r_both.status_code == 200
        data_before = r_both.json()
        assert data_before["is_synthetic"] is True
        for ep in ("mortality", "readmission_30d"):
            pred = data_before["predictions"][ep]
            assert 0.0 <= pred["calibrated_probability"] <= 1.0
            assert pred["missing_note_fallback_used"] is False

        # Run SHAP & IG on same input -> must NOT alter subsequent predictions
        r_shap = await client.post(
            "/api/v1/xai/shap",
            headers=headers,
            json={"task": "mortality", "top_k_features": 5, "patient": payload},
        )
        assert r_shap.status_code == 200
        assert len(r_shap.json()["top_contributing_features"]) == 5

        r_ig = await client.post(
            "/api/v1/xai/integrated-gradients",
            headers=headers,
            json={"task": "mortality", "n_steps": 4, "top_k_tokens": 8, "patient": payload},
        )
        assert r_ig.status_code == 200
        ig_json = r_ig.json()
        assert ig_json["status"] == "attributed"
        # PHI protection: never echo raw note or raw patient ID digits
        assert "Denies chest pain" not in str(ig_json)
        assert "99988" not in str(ig_json)

        r_after = await client.post(
            "/api/v1/risk/predict",
            headers=headers,
            json={"task": "both", "include_clinical_note": True, "patient": payload},
        )
        assert r_after.status_code == 200
        data_after = r_after.json()
        assert (
            data_before["predictions"]["mortality"]["calibrated_probability"]
            == pytest.approx(data_after["predictions"]["mortality"]["calibrated_probability"], abs=1e-9)
        )

        # Missing note & missing labs handled safely (testing both single-endpoint shortcuts)
        sparse_patient = {"age_at_admission": None, "pre_index_diagnoses": [{"icd_code": "4019"}]}
        r_mort = await client.post(
            "/api/v1/risk/mortality",
            headers=headers,
            json=sparse_patient,
        )
        assert r_mort.status_code == 200
        assert "mortality" in r_mort.json()["predictions"]

        r_sparse = await client.post(
            "/api/v1/risk/readmission",
            headers=headers,
            json=sparse_patient,
        )
        assert r_sparse.status_code == 200
        sp_out = r_sparse.json()["predictions"]["readmission_30d"]
        assert sp_out["missing_note_fallback_used"] is True
        assert sp_out["p_text"] is None
        assert len(sp_out["missing_information_warnings"]) > 0


@pytest.mark.anyio
async def test_medication_recommendation_safety_orm_enforcement_and_unified_cdss(
    db_session: Session,
) -> None:
    # Seed PostgreSQL safety ORM rows inside savepoint transaction (rolled back after test)
    db_session.add_all(
        [
            DrugIngredient(ingredient_id=1, name="synth_warfarin", drugbank_id="T_DB1", rxnorm_cui="T_RX1"),
            DrugIngredient(ingredient_id=2, name="synth_aspirin", drugbank_id="T_DB2", rxnorm_cui="T_RX2"),
            DrugIngredient(ingredient_id=4, name="synth_lisinopril", drugbank_id="T_DB4", rxnorm_cui="T_RX4"),
            DrugIngredient(ingredient_id=6, name="synth_metformin", drugbank_id="T_DB6", rxnorm_cui="T_RX6"),
        ]
    )
    db_session.flush()
    db_session.add(
        DdiRule(
            ingredient_a_id=1,
            ingredient_b_id=2,
            severity="major",
            description="PostgreSQL ORM test major bleeding DDI rule.",
            source_version="TEST_PG_V1",
        )
    )
    db_session.add(
        ContraindicationRule(
            ingredient_id=6,
            rule_type="organ_function",
            condition_spec={"creatinine_gt": 1.5},
            severity="contraindicated",
            description="PostgreSQL ORM test elevated creatinine rule.",
        )
    )
    db_session.commit()

    headers = _create_user_headers(db_session, "p9_cdss_clinician", UserRole.CLINICIAN)
    payload = _sample_patient_payload()
    payload["vitals_and_labs"]["creatinine"] = 2.4  # Triggers metformin contraindication in ORM

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Deterministic safety endpoint uses PostgreSQL ORM rules directly
        r_safe = await client.post(
            "/api/v1/cdss/safety/screen",
            headers=headers,
            json={
                "candidate_ingredient_ids": [2, 6, 4],
                "patient": payload,
                "rule_source_mode": "postgresql",
            },
        )
        assert r_safe.status_code == 200
        safe_data = r_safe.json()
        assert safe_data["safety_rule_source"] == "postgresql_safety_orm"
        assert safe_data["is_synthetic_rules"] is False
        flagged_ids = {c["candidate_ingredient_id"] for c in safe_data["flagged_candidates"]}
        elig_ids = {c["candidate_ingredient_id"] for c in safe_data["eligible_candidates"]}
        assert {2, 6}.issubset(flagged_ids)
        assert {2, 6}.isdisjoint(elig_ids)
        assert 4 in elig_ids
        assert safe_data["eligible_candidates"][0]["ddi_disclaimer"] is not None

        # 2. Unseen patient inductive medication ranking with PostgreSQL safety enforcement
        r_meds = await client.post(
            "/api/v1/cdss/medications/recommend",
            headers=headers,
            json={"patient": payload, "top_k": 8, "rule_source_mode": "auto"},
        )
        assert r_meds.status_code == 200
        med_data = r_meds.json()
        assert med_data["output_label"] == "Medication Candidates (For Clinician Review)"
        assert med_data["inductive_retraining_required"] is False
        assert {2, 6}.isdisjoint({c["candidate_ingredient_id"] for c in med_data["eligible_candidates"]})

        # 3. Missing clinical info (creatinine omitted for metformin) -> unresolved, NEVER eligible
        missing_state = {"active_ingredient_ids": [], "known_allergy_classes": [], "vitals_and_labs": {}}
        r_unres = await client.post(
            "/api/v1/cdss/safety/screen",
            headers=headers,
            json={
                "candidate_ingredient_ids": [6],
                "patient": missing_state,
                "rule_source_mode": "postgresql",
            },
        )
        assert r_unres.status_code == 200
        assert len(r_unres.json()["unresolved_candidates"]) == 1
        assert len(r_unres.json()["eligible_candidates"]) == 0

        # 4. GNNExplainer + Unified Clinical Decision Support assess endpoint
        r_gnn = await client.post(
            "/api/v1/xai/gnn-explainer",
            headers=headers,
            json={"target_ingredient_id": 2, "epochs": 10, "patient": payload},
        )
        assert r_gnn.status_code == 200
        gnn_body = r_gnn.json()
        assert gnn_body["safety_rules"]["overridden_by_xai"] is False
        assert gnn_body["safety_rules"]["is_eligible"] is False

        r_cdss = await client.post(
            "/api/v1/decision-support/assess",
            headers=headers,
            json={
                "risk_task": "mortality",
                "top_k_medications": 5,
                "shap_top_k": 5,
                "ig_n_steps": 4,
                "gnn_epochs": 10,
                "rule_source_mode": "auto",
                "patient": payload,
            },
        )
        assert r_cdss.status_code == 200
        cdss = r_cdss.json()
        assert cdss["output_label"] == "Medication Candidates (For Clinician Review)"
        assert cdss["is_synthetic"] is True
        assert "mortality" in cdss["risk_assessment"]
        assert "mortality" in cdss["risk_prediction_explanations"]
        assert "model_evidence" in cdss["medication_ranking_explanations"]
        assert "Denies chest pain" not in str(cdss)

        r_uxai = await client.post(
            "/api/v1/xai/unified",
            headers=headers,
            json={
                "risk_task": "mortality",
                "top_k_medications": 5,
                "shap_top_k": 5,
                "ig_n_steps": 4,
                "gnn_epochs": 10,
                "rule_source_mode": "auto",
                "patient": payload,
            },
        )
        assert r_uxai.status_code == 200
        uxai = r_uxai.json()
        assert "risk_prediction_explanations" in uxai
        assert "medication_ranking_explanations" in uxai
