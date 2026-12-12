"""Phase 12D Integration Tests: FastAPI Failure Handling, Leakage Validation & Security."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.database import engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.user import User, UserRole
from backend.app.services.model_registry import get_model_registry

TEST_JWT_SECRET = "phase12d-integration-test-jwt-secret-32b"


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
) -> dict[str, str]:
    user = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=f"Phase12D {username}",
        hashed_password=hash_password("StrongPass!123"),
        role=role.value,
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    tok = create_access_token(subject=user.user_id, role=user.role)
    return {"Authorization": f"Bearer {tok}"}


def _base_patient() -> dict:
    return {
        "age_at_admission": 66.0,
        "gender": "M",
        "is_age_89_plus": False,
        "has_icu_stay": True,
        "icu_stay_count": 1,
        "vitals_and_labs": {"heart_rate": 90.0, "creatinine": 1.2},
        "pre_index_diagnoses": [{"icd_code": "4280"}],
        "historical_medications": [{"ingredient_id": 1, "drug_name": "SynthWarfarin 5mg", "is_historical": True}],
        "active_ingredient_ids": [1],
        "known_allergy_classes": [],
        "clinical_note_text": "Synthetic pre-index clinical assessment for API testing.",
    }


@pytest.mark.anyio
async def test_phase12d_api_leakage_rejections_rbac_and_missing_data_warnings(db_session: Session) -> None:
    """Verify temporal/billing leakage rejection, RBAC barriers, and missing-data warning responses."""
    clinician_headers = _create_user_headers(db_session, "p12d_clin", UserRole.CLINICIAN)
    researcher_headers = _create_user_headers(db_session, "p12d_res", UserRole.RESEARCHER)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Tampered JWT -> 401
        r_bad_tok = await client.get(
            "/api/v1/decision-support/models/status",
            headers={"Authorization": "Bearer tampered.jwt.token"},
        )
        assert r_bad_tok.status_code == 401

        # 2. Researcher cannot access admin-only user directory -> 403
        r_forbid = await client.get("/api/v1/users", headers=researcher_headers)
        assert r_forbid.status_code == 403

        # 3. Malformed payload schema -> 422
        r_bad_schema = await client.post(
            "/api/v1/clinical-inputs/validate",
            headers=clinician_headers,
            json={"age_at_admission": "not_a_float"},
        )
        assert r_bad_schema.status_code == 422

        # 4. Billing code leakage rejected -> 422
        billing_payload = _base_patient()
        billing_payload["pre_index_diagnoses"] = [{"icd_code": "4280", "is_billing_code": True}]
        r_bill = await client.post(
            "/api/v1/risk/mortality",
            headers=clinician_headers,
            json={"task": "mortality", "include_clinical_note": False, "patient": billing_payload},
        )
        assert r_bill.status_code == 422
        assert "billing" in str(r_bill.json()["detail"]).lower()

        # 5. Discharge summary leakage on 24h mortality endpoint rejected -> 422
        ds_payload = _base_patient()
        ds_payload["note_is_discharge_summary"] = True
        r_ds = await client.post(
            "/api/v1/risk/mortality",
            headers=clinician_headers,
            json={"task": "mortality", "include_clinical_note": True, "patient": ds_payload},
        )
        assert r_ds.status_code == 422
        assert "discharge" in str(r_ds.json()["detail"]).lower()

        # 6. Post-index measurement rejected -> 422
        admit = datetime(2025, 3, 1, 8, 0, tzinfo=timezone.utc)
        idx_t = datetime(2025, 3, 2, 8, 0, tzinfo=timezone.utc)
        post_payload = _base_patient()
        post_payload["admission_time"] = admit.isoformat()
        post_payload["prediction_index_time"] = idx_t.isoformat()
        post_payload["timestamped_measurements"] = [
            {"name": "heart_rate", "value": 100.0, "charttime": (idx_t + timedelta(minutes=5)).isoformat()}
        ]
        r_post = await client.post(
            "/api/v1/clinical-inputs/validate",
            headers=clinician_headers,
            json=post_payload,
        )
        assert r_post.status_code == 422

        # 7. Sparse missing-information input on Unified CDSS -> 200 with explicit warnings & label
        sparse_patient = {
            "age_at_admission": None,
            "gender": None,
            "is_age_89_plus": False,
            "has_icu_stay": False,
            "icu_stay_count": 0,
            "vitals_and_labs": {},
            "pre_index_diagnoses": [{"icd_code": "4280"}],
            "historical_medications": [],
            "active_ingredient_ids": [],
            "known_allergy_classes": [],
            "clinical_note_text": None,
        }
        r_cdss = await client.post(
            "/api/v1/decision-support/assess",
            headers=clinician_headers,
            json={
                "patient": sparse_patient,
                "risk_task": "mortality",
                "top_k_medications": 5,
                "shap_top_k": 3,
                "ig_n_steps": 4,
                "gnn_epochs": 10,
                "rule_source_mode": "synthetic_reference",
            },
        )
        assert r_cdss.status_code == 200
        cdss = r_cdss.json()
        assert cdss["is_synthetic"] is True
        assert cdss["medication_candidates"]["output_label"] == "Medication Candidates (For Clinician Review)"
        assert len(cdss["missing_information_warnings"]) > 0
        assert "Secret" not in str(cdss)


@pytest.mark.anyio
async def test_phase12d_api_graceful_failure_db_jwt_and_model_errors(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify internal DB, JWT misconfiguration, and ML failures return sanitized error responses."""
    clinician_headers = _create_user_headers(db_session, "p12d_fail_user", UserRole.CLINICIAN)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Broken model dependency fails cleanly with 500 & zero traceback/secret exposure
        class _BrokenRegistry:
            def status(self) -> dict:
                raise RuntimeError("Simulated missing checkpoint secret=TOPSECRET_LEAK")

        app.dependency_overrides[get_model_registry] = lambda: _BrokenRegistry()
        r_mod_err = await client.get("/api/v1/decision-support/models/status", headers=clinician_headers)
        assert r_mod_err.status_code == 500
        assert r_mod_err.json() == {"detail": "An unexpected internal server error occurred."}
        assert "TOPSECRET_LEAK" not in r_mod_err.text
        app.dependency_overrides.pop(get_model_registry, None)

        # 2. Simulated SQLAlchemyError -> 503 sanitized DB error
        def _broken_db():
            raise SQLAlchemyError("Simulated connection drop password=secret")
            yield  # pragma: no cover

        orig_get_db = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = _broken_db
        r_db_err = await client.get("/api/v1/patients", headers=clinician_headers)
        assert r_db_err.status_code == 503
        assert r_db_err.json() == {"detail": "A database error occurred while processing the request."}
        assert "password=secret" not in r_db_err.text
        if orig_get_db is not None:
            app.dependency_overrides[get_db] = orig_get_db

        # 3. Placeholder JWT secret -> 503 safe configuration failure
        monkeypatch.setattr(settings, "JWT_SECRET_KEY", "CHANGE_ME_PLACEHOLDER")
        r_jwt_err = await client.get("/api/v1/decision-support/models/status", headers=clinician_headers)
        assert r_jwt_err.status_code == 503
        assert r_jwt_err.json() == {"detail": "Authentication service is not configured."}
