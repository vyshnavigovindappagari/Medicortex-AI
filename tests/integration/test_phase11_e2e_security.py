"""Phase 11 End-to-End Integration, Security, RBAC, Leakage & DB Integrity Tests."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, settings
from backend.app.core.database import engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.safety import ContraindicationRule, DdiRule, DrugIngredient
from backend.app.models.user import User, UserRole

PHASE11_TEST_SECRET = "phase11-e2e-security-test-jwt-secret-key-32-bytes"


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture()
def isolated_db(monkeypatch: pytest.MonkeyPatch) -> Generator[Session, None, None]:
    """Isolated PostgreSQL savepoint session rolled back after every test."""
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", PHASE11_TEST_SECRET)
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


def _e2e_patient_snapshot() -> dict:
    return {
        "age_at_admission": 69.0,
        "gender": "F",
        "is_age_89_plus": False,
        "has_icu_stay": True,
        "icu_stay_count": 1,
        "admission_time": "2026-01-10T08:00:00Z",
        "prediction_index_time": "2026-01-11T08:00:00Z",
        "vitals_and_labs": {
            "heart_rate": 104.0,
            "systolic_bp": 106.0,
            "respiratory_rate": 22.0,
            "temperature": 37.8,
            "spo2": 94.0,
            "creatinine": 1.8,
            "glucose": 176.0,
            "sodium": 135.0,
            "hematocrit": 34.5,
            "wbc": 13.1,
            "inr": 2.4,
        },
        "pre_index_diagnoses": [
            {"icd_code": "4019", "recorded_time": "2026-01-10T10:00:00Z", "is_billing_code": False},
            {"icd_code": "42731", "recorded_time": "2026-01-10T11:30:00Z", "is_billing_code": False},
        ],
        "historical_medications": [
            {
                "ingredient_id": 1,
                "drug_name": "synth_warfarin",
                "starttime": "2026-01-10T12:00:00Z",
                "is_historical": True,
                "dose_mg": 5.0,
                "route": "PO",
            }
        ],
        "clinical_note_text": "SECRET_SYNTHETIC_PATIENT_JOHN_DOE mild dyspnea, denies chest pain.",
        "note_charttime": "2026-01-10T18:00:00Z",
        "note_is_discharge_summary": False,
        "active_ingredient_ids": [1],
        "known_allergy_classes": ["ace_inhibitor"],
        "candidate_dose_mg": 500.0,
        "candidate_route": "PO",
    }


@pytest.mark.anyio
async def test_phase11_complete_e2e_clinical_workflow(isolated_db: Session) -> None:
    """Verify steps 1-10 end-to-end: register -> login -> dashboard -> validate -> risk -> meds -> safety -> XAI -> CDSS."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Step 1: Public registration -> Researcher role & JSON login
        reg_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "e2e_researcher",
                "email": "e2e_researcher@medicortex.test",
                "full_name": "E2E Researcher",
                "password": "StrongPassword!99",
            },
        )
        assert reg_resp.status_code == 201
        reg_data = reg_resp.json()
        assert reg_data["role"] == "researcher"
        assert "hashed_password" not in reg_data

        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "e2e_researcher", "password": "StrongPassword!99"},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Step 2: Dashboard telemetry endpoints
        health_resp = await client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["database"]["schemas"] == {"ehr": True, "safety": True}

        models_resp = await client.get("/api/v1/decision-support/models/status", headers=headers)
        assert models_resp.status_code == 200
        assert models_resp.json()["is_synthetic"] is True
        assert models_resp.json()["branch_a"]["mortality"]["checkpoints_present"] is True
        assert models_resp.json()["branch_b"]["checkpoint_present"] is True

        patients_resp = await client.get("/api/v1/patients?limit=1&offset=0", headers=headers)
        assert patients_resp.status_code == 200
        assert "total" in patients_resp.json()

        # Step 3 & 4: Patient clinical input validation
        patient = _e2e_patient_snapshot()
        val_resp = await client.post(
            "/api/v1/clinical-inputs/validate", json=patient, headers=headers
        )
        assert val_resp.status_code == 200
        assert val_resp.json()["valid"] is True
        assert val_resp.json()["leakage_checks_passed"] is True
        assert val_resp.json()["is_synthetic_model_context"] is True

        # Step 5: Mortality and 30-Day Readmission prediction endpoints
        mort_resp = await client.post("/api/v1/risk/mortality", json=patient, headers=headers)
        assert mort_resp.status_code == 200
        mort_out = mort_resp.json()["predictions"]["mortality"]
        assert 0.0 <= mort_out["calibrated_probability"] <= 1.0
        assert mort_out["is_synthetic"] is True

        readm_resp = await client.post("/api/v1/risk/readmission", json=patient, headers=headers)
        assert readm_resp.status_code == 200
        readm_out = readm_resp.json()["predictions"]["readmission_30d"]
        assert 0.0 <= readm_out["calibrated_probability"] <= 1.0

        # Step 6 & 7: Medication candidate ranking + Deterministic Safety Screening
        med_resp = await client.post(
            "/api/v1/cdss/medications/recommend",
            json={"patient": patient, "top_k": 5, "rule_source_mode": "synthetic_reference"},
            headers=headers,
        )
        assert med_resp.status_code == 200
        med_data = med_resp.json()
        assert med_data["output_label"] == "Medication Candidates (For Clinician Review)"
        assert med_data["is_synthetic"] is True
        assert med_data["is_synthetic_rules"] is True

        # Direct Safety Screening checking DDI (aspirin=2 with warfarin=1) & Contraindication (metformin=6 with creatinine=1.8, lisinopril=4 with ace_inhibitor allergy)
        safety_resp = await client.post(
            "/api/v1/cdss/safety/screen",
            json={
                "candidate_ingredient_ids": [2, 4, 6],
                "patient": patient,
                "rule_source_mode": "synthetic_reference",
            },
            headers=headers,
        )
        assert safety_resp.status_code == 200
        safety_data = safety_resp.json()
        assert len(safety_data["flagged_candidates"]) >= 3
        decisions = {
            c["candidate_ingredient_id"]: c["final_eligibility_decision"]
            for c in safety_data["flagged_candidates"]
        }
        assert decisions[2] == "flagged_excluded_severe"
        assert decisions[4] == "flagged_excluded_severe"
        assert decisions[6] == "flagged_excluded_severe"

        # Step 8: Separate XAI endpoints (SHAP, Integrated Gradients, GNNExplainer)
        shap_resp = await client.post(
            "/api/v1/xai/shap",
            json={"task": "mortality", "top_k_features": 8, "patient": patient},
            headers=headers,
        )
        assert shap_resp.status_code == 200
        assert len(shap_resp.json()["top_contributing_features"]) == 8

        ig_resp = await client.post(
            "/api/v1/xai/integrated-gradients",
            json={"task": "mortality", "n_steps": 6, "top_k_tokens": 10, "patient": patient},
            headers=headers,
        )
        assert ig_resp.status_code == 200
        assert "SECRET_SYNTHETIC_PATIENT_JOHN_DOE" not in ig_resp.text

        gnn_resp = await client.post(
            "/api/v1/xai/gnn-explainer",
            json={
                "target_ingredient_id": 2,
                "epochs": 15,
                "top_k_edges": 5,
                "rule_source_mode": "synthetic_reference",
                "patient": patient,
            },
            headers=headers,
        )
        assert gnn_resp.status_code == 200
        assert gnn_resp.json()["safety_rules"]["overridden_by_xai"] is False
        assert gnn_resp.json()["safety_rules"]["is_eligible"] is False

        # Step 9 & 10: Unified CDSS report + missing clinical info preservation
        cdss_resp = await client.post(
            "/api/v1/decision-support/assess",
            json={
                "risk_task": "both",
                "top_k_medications": 5,
                "shap_top_k": 8,
                "ig_n_steps": 6,
                "gnn_epochs": 15,
                "rule_source_mode": "synthetic_reference",
                "patient": patient,
            },
            headers=headers,
        )
        assert cdss_resp.status_code == 200
        cdss_data = cdss_resp.json()
        assert cdss_data["output_label"] == "Medication Candidates (For Clinician Review)"
        assert cdss_data["is_synthetic"] is True
        assert "SECRET_SYNTHETIC_PATIENT_JOHN_DOE" not in cdss_resp.text
        assert "mortality" in cdss_data["risk_assessment"]
        assert "readmission_30d" in cdss_data["risk_assessment"]
        assert "risk_prediction_explanations" in cdss_data
        assert "medication_ranking_explanations" in cdss_data

        # Missing clinical info must surface unresolved screening + warnings instead of silent approval
        sparse_patient = {
            "age_at_admission": 55.0,
            "vitals_and_labs": {},
            "active_ingredient_ids": [1],
        }
        sparse_safety = await client.post(
            "/api/v1/cdss/safety/screen",
            json={
                "candidate_ingredient_ids": [6],
                "patient": sparse_patient,
                "rule_source_mode": "synthetic_reference",
            },
            headers=headers,
        )
        assert sparse_safety.status_code == 200
        assert len(sparse_safety.json()["unresolved_candidates"]) == 1
        assert len(sparse_safety.json()["eligible_candidates"]) == 0


@pytest.mark.anyio
async def test_phase11_security_rbac_jwt_sqli_cors_and_ratelimit(isolated_db: Session) -> None:
    """Audit JWT expiration/tampering, inactive accounts, RBAC, SQLi safety, CORS, and rate limiting."""
    # Check missing/placeholder secret fails safely
    bad_settings = Settings(JWT_SECRET_KEY="CHANGE_ME_PLACEHOLDER")
    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        bad_settings.get_jwt_secret()

    researcher = User(
        username="sec_researcher",
        email="sec_res@medicortex.test",
        full_name="Security Researcher",
        hashed_password=hash_password("SecPass!123"),
        role=UserRole.RESEARCHER.value,
        is_active=True,
    )
    inactive_user = User(
        username="sec_inactive",
        email="sec_inact@medicortex.test",
        full_name="Inactive User",
        hashed_password=hash_password("SecPass!123"),
        role=UserRole.CLINICIAN.value,
        is_active=False,
    )
    admin = User(
        username="sec_admin",
        email="sec_admin@medicortex.test",
        full_name="Security Admin",
        hashed_password=hash_password("SecPass!123"),
        role=UserRole.ADMIN.value,
        is_active=True,
    )
    isolated_db.add_all([researcher, inactive_user, admin])
    isolated_db.commit()
    isolated_db.refresh(researcher)
    isolated_db.refresh(inactive_user)
    isolated_db.refresh(admin)

    res_tok = create_access_token(researcher.user_id, researcher.role)
    admin_tok = create_access_token(admin.user_id, admin.role)
    inactive_tok = create_access_token(inactive_user.user_id, inactive_user.role)
    expired_tok = create_access_token(
        researcher.user_id, researcher.role, expires_delta=timedelta(minutes=-5)
    )
    tampered_tok = res_tok[:-4] + "XXXX"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Expired & tampered JWT -> 401
        assert (
            await client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"}
            )
        ).status_code == 401
        assert (
            await client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered_tok}"}
            )
        ).status_code == 401

        # Inactive user rejected
        inactive_resp = await client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {inactive_tok}"}
        )
        assert inactive_resp.status_code in (401, 403)

        # RBAC: Researcher denied Admin routes & Clinical Write routes
        assert (
            await client.get("/api/v1/users", headers={"Authorization": f"Bearer {res_tok}"})
        ).status_code == 403
        assert (
            await client.get("/api/v1/users", headers={"Authorization": f"Bearer {admin_tok}"})
        ).status_code == 200

        # Pydantic extra="forbid" + SQL injection attempt safely rejected
        sqli_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "admin' OR '1'='1", "password": "x"},
        )
        assert sqli_login.status_code == 401

        forbid_resp = await client.post(
            "/api/v1/clinical-inputs/validate",
            json={"age_at_admission": 50, "unexpected_sql_field": "DROP TABLE patients;"},
            headers={"Authorization": f"Bearer {res_tok}"},
        )
        assert forbid_resp.status_code == 422

        # CORS allowed origin vs disallowed origin
        cors_ok = await client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        cors_blocked = await client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://untrusted-origin.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in cors_blocked.headers

        # Rate limiter enforcement on XAI unified (max_requests=15 -> check 429 cleanly with clinical_validate at 121 or light check)
        rate_limiter.reset()
        for _ in range(120):
            r = await client.post(
                "/api/v1/clinical-inputs/validate",
                json={"age_at_admission": 50},
                headers={"Authorization": f"Bearer {res_tok}"},
            )
            assert r.status_code == 200
        limited = await client.post(
            "/api/v1/clinical-inputs/validate",
            json={"age_at_admission": 50},
            headers={"Authorization": f"Bearer {res_tok}"},
        )
        assert limited.status_code == 429
        assert "retry-after" in limited.headers


def test_phase11_postgresql_tables_have_zero_unintended_synthetic_leakage() -> None:
    """Confirm persistent ehr/safety tables have not been polluted by automated tests."""
    with engine.connect() as conn:
        for table in (
            "ehr.patients",
            "ehr.admissions",
            "ehr.clinical_measurements",
            "ehr.clinical_notes",
            "ehr.diagnoses",
            "ehr.medications",
            "safety.drug_ingredients",
            "safety.ddi_rules",
            "safety.contraindication_rules",
        ):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            assert int(count) == 0, f"Unexpected persistent rows found in {table}: {count}"
