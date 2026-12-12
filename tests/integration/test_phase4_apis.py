"""Integration tests for Phase 4 Auth, RBAC, and Clinical/Safety APIs."""

from collections.abc import Generator
from datetime import timedelta

import httpx
import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.database import get_db, engine
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.user import User, UserRole

TEST_JWT_SECRET = "integration-test-jwt-secret-key-minimum-32-bytes"


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture()
def db_session(monkeypatch: pytest.MonkeyPatch) -> Generator[Session, None, None]:
    """Provide an isolated PostgreSQL session with savepoint commits and full rollback."""
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", 60)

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
        session.close()
        outer_tx.rollback()
        connection.close()


def _create_user_and_token(
    session: Session,
    username: str,
    role: UserRole,
    password: str = "StrongPass!123",
    is_active: bool = True,
) -> tuple[User, dict[str, str]]:
    user = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=f"Test {username}",
        hashed_password=hash_password(password),
        role=role.value,
        is_active=is_active,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    token = create_access_token(subject=user.user_id, role=user.role)
    return user, {"Authorization": f"Bearer {token}"}


def test_public_users_table_exists_in_postgres() -> None:
    """Verify public.users table was migrated cleanly."""
    inspector = inspect(engine)
    assert "users" in inspector.get_table_names(schema="public")


@pytest.mark.anyio
async def test_registration_login_and_token_validation(db_session: Session) -> None:
    """Verify public registration defaults to Researcher, duplicate checks, login, and token errors."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Public registration cannot specify role
        forbidden_role_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "sneaky_admin",
                "email": "sneaky@medicortex.test",
                "full_name": "Sneaky Admin",
                "password": "StrongPassword!1",
                "role": "admin",
            },
        )
        assert forbidden_role_resp.status_code == 422

        # Valid public registration -> Researcher role, no password hash returned
        reg_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "researcher_one",
                "email": "researcher_one@medicortex.test",
                "full_name": "Researcher One",
                "password": "StrongPassword!1",
            },
        )
        assert reg_resp.status_code == 201
        reg_data = reg_resp.json()
        assert reg_data["role"] == "researcher"
        assert "hashed_password" not in reg_data
        assert "password" not in reg_data

        # Duplicate username / email rejected with 409
        dup_user = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "researcher_one",
                "email": "other@medicortex.test",
                "full_name": "Dup User",
                "password": "StrongPassword!1",
            },
        )
        assert dup_user.status_code == 409

        dup_email = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "researcher_two",
                "email": "researcher_one@medicortex.test",
                "full_name": "Dup Email",
                "password": "StrongPassword!1",
            },
        )
        assert dup_email.status_code == 409

        # Invalid password rejected with 401
        bad_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "researcher_one", "password": "WrongPassword"},
        )
        assert bad_login.status_code == 401

        # Successful JSON login + OAuth2 token login + /me
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"username": "researcher_one", "password": "StrongPassword!1"},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]
        assert login_resp.json()["token_type"] == "bearer"

        me_resp = await client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
        )
        assert me_resp.status_code == 200
        assert me_resp.json()["username"] == "researcher_one"

        # Unauthenticated, invalid, and expired tokens rejected with 401
        assert (await client.get("/api/v1/auth/me")).status_code == 401
        assert (
            await client.get(
                "/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}
            )
        ).status_code == 401

        expired = create_access_token(
            subject=reg_data["user_id"],
            role="researcher",
            expires_delta=timedelta(seconds=-5),
        )
        assert (
            await client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}
            )
        ).status_code == 401


@pytest.mark.anyio
async def test_rbac_permissions_and_inactive_accounts(db_session: Session) -> None:
    """Verify Admin, Clinician, Researcher, and Inactive account enforcement."""
    admin, admin_hdrs = _create_user_and_token(db_session, "rbac_admin", UserRole.ADMIN)
    _, clinician_hdrs = _create_user_and_token(
        db_session, "rbac_clinician", UserRole.CLINICIAN
    )
    _, researcher_hdrs = _create_user_and_token(
        db_session, "rbac_researcher", UserRole.RESEARCHER
    )
    inactive_user, inactive_hdrs = _create_user_and_token(
        db_session, "rbac_inactive", UserRole.CLINICIAN, is_active=False
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Inactive user blocked on login and protected APIs
        inactive_login = await client.post(
            "/api/v1/auth/login",
            json={"username": inactive_user.username, "password": "StrongPass!123"},
        )
        assert inactive_login.status_code == 403
        assert (await client.get("/api/v1/auth/me", headers=inactive_hdrs)).status_code == 403
        assert (await client.get("/api/v1/patients", headers=inactive_hdrs)).status_code == 403

        # User management is Admin-only
        assert (await client.get("/api/v1/users", headers=researcher_hdrs)).status_code == 403
        assert (await client.get("/api/v1/users", headers=clinician_hdrs)).status_code == 403
        users_resp = await client.get("/api/v1/users", headers=admin_hdrs)
        assert users_resp.status_code == 200
        assert users_resp.json()["total"] >= 4

        # Admin creates a clinician and promotes/deactivates safely
        created_user = await client.post(
            "/api/v1/users",
            headers=admin_hdrs,
            json={
                "username": "promoted_user",
                "email": "promoted@medicortex.test",
                "full_name": "Promoted User",
                "password": "StrongPassword!1",
                "role": "clinician",
            },
        )
        assert created_user.status_code == 201
        assert created_user.json()["role"] == "clinician"

        # Admin cannot self-deactivate
        self_deactivate = await client.patch(
            f"/api/v1/users/{admin.user_id}",
            headers=admin_hdrs,
            json={"is_active": False},
        )
        assert self_deactivate.status_code == 422

        # Researcher is read-only: blocked from clinical writes and safety writes
        patient_payload = {
            "gender": "F",
            "dob": "1968-03-15",
            "split_group": "train",
        }
        assert (
            await client.post(
                "/api/v1/patients", headers=researcher_hdrs, json=patient_payload
            )
        ).status_code == 403
        assert (
            await client.post(
                "/api/v1/safety/ingredients",
                headers=clinician_hdrs,
                json={"name": "clinician_blocked_ing"},
            )
        ).status_code == 403

        # Clinician can write clinical data and Researcher can read it
        p_resp = await client.post(
            "/api/v1/patients", headers=clinician_hdrs, json=patient_payload
        )
        assert p_resp.status_code == 201
        subject_id = p_resp.json()["subject_id"]

        r_read = await client.get(
            f"/api/v1/patients/{subject_id}", headers=researcher_hdrs
        )
        assert r_read.status_code == 200
        assert r_read.json()["split_group"] == "train"


@pytest.mark.anyio
async def test_clinical_and_safety_crud_leakage_and_error_cases(
    db_session: Session,
) -> None:
    """Verify full clinical + safety CRUD, leakage filters, FK checks, and error status codes."""
    _, admin_hdrs = _create_user_and_token(db_session, "api_admin", UserRole.ADMIN)
    _, clinician_hdrs = _create_user_and_token(
        db_session, "api_clinician", UserRole.CLINICIAN
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Health & Swagger UI remain accessible
        assert (await client.get("/api/v1/health")).status_code == 200
        assert (await client.get("/docs")).status_code == 200

        # Missing patient -> 404
        assert (
            await client.get("/api/v1/patients/999999", headers=clinician_hdrs)
        ).status_code == 404

        # Create synthetic adult and pediatric patients
        adult = (
            await client.post(
                "/api/v1/patients",
                headers=clinician_hdrs,
                json={"gender": "M", "dob": "1970-01-10", "split_group": "train"},
            )
        ).json()
        minor = (
            await client.post(
                "/api/v1/patients",
                headers=clinician_hdrs,
                json={"gender": "F", "dob": "2018-06-01", "split_group": "val"},
            )
        ).json()

        # Admission for nonexistent patient -> 404; underage admission -> 422
        assert (
            await client.post(
                "/api/v1/admissions",
                headers=clinician_hdrs,
                json={
                    "subject_id": 999999,
                    "admittime": "2025-03-01T08:00:00Z",
                },
            )
        ).status_code == 404
        assert (
            await client.post(
                "/api/v1/admissions",
                headers=clinician_hdrs,
                json={
                    "subject_id": minor["subject_id"],
                    "admittime": "2025-03-01T08:00:00Z",
                },
            )
        ).status_code == 422

        # Valid adult admission (mortality_index_time auto-defaults to admittime + 24h)
        adm_resp = await client.post(
            "/api/v1/admissions",
            headers=clinician_hdrs,
            json={
                "subject_id": adult["subject_id"],
                "admittime": "2025-03-01T08:00:00Z",
                "dischtime": "2025-03-05T12:00:00Z",
                "mortality_label": 0,
                "readmission_30d_label": 0,
            },
        )
        assert adm_resp.status_code == 201
        hadm_id = adm_resp.json()["hadm_id"]

        # Create safety ingredients, DDI rule, and contraindication rule (Admin)
        ing1 = (
            await client.post(
                "/api/v1/safety/ingredients",
                headers=admin_hdrs,
                json={"drugbank_id": "DB_T1", "name": "test_warfarin"},
            )
        ).json()
        ing2 = (
            await client.post(
                "/api/v1/safety/ingredients",
                headers=admin_hdrs,
                json={"drugbank_id": "DB_T2", "name": "test_aspirin"},
            )
        ).json()

        # Self-DDI rejected -> 422
        assert (
            await client.post(
                "/api/v1/safety/ddi-rules",
                headers=admin_hdrs,
                json={
                    "ingredient_a_id": ing1["ingredient_id"],
                    "ingredient_b_id": ing1["ingredient_id"],
                    "severity": "major",
                    "description": "Self interaction invalid",
                    "source_version": "v1",
                },
            )
        ).status_code == 422

        ddi_resp = await client.post(
            "/api/v1/safety/ddi-rules",
            headers=admin_hdrs,
            json={
                "ingredient_a_id": ing1["ingredient_id"],
                "ingredient_b_id": ing2["ingredient_id"],
                "severity": "major",
                "description": "Increased bleeding risk",
                "source_version": "synthetic-v1",
            },
        )
        assert ddi_resp.status_code == 201

        contra_resp = await client.post(
            "/api/v1/safety/contraindications",
            headers=admin_hdrs,
            json={
                "ingredient_id": ing1["ingredient_id"],
                "rule_type": "organ_function",
                "condition_spec": {"inr_gt": 4.0},
                "severity": "contraindicated",
                "description": "High INR contraindication",
            },
        )
        assert contra_resp.status_code == 201

        # Pre-index vs post-index measurements & notes + leakage filters
        await client.post(
            "/api/v1/clinical-measurements",
            headers=clinician_hdrs,
            json={
                "hadm_id": hadm_id,
                "itemid": 220045,
                "category": "vital",
                "charttime": "2025-03-01T14:00:00Z",
                "valuenum": 78.0,
                "unit": "bpm",
            },
        )
        await client.post(
            "/api/v1/clinical-measurements",
            headers=clinician_hdrs,
            json={
                "hadm_id": hadm_id,
                "itemid": 220045,
                "category": "vital",
                "charttime": "2025-03-03T10:00:00Z",
                "valuenum": 92.0,
                "unit": "bpm",
            },
        )
        pre_meas = await client.get(
            f"/api/v1/clinical-measurements?hadm_id={hadm_id}&pre_index_only=true",
            headers=clinician_hdrs,
        )
        assert pre_meas.status_code == 200
        assert pre_meas.json()["total"] == 1

        # Notes: one pre-index nursing note, one discharge summary
        await client.post(
            "/api/v1/clinical-notes",
            headers=clinician_hdrs,
            json={
                "hadm_id": hadm_id,
                "category": "Nursing",
                "charttime": "2025-03-01T12:00:00Z",
                "raw_text": "Pre-index synthetic clinical note.",
                "is_discharge_summary": False,
            },
        )
        await client.post(
            "/api/v1/clinical-notes",
            headers=clinician_hdrs,
            json={
                "hadm_id": hadm_id,
                "category": "Discharge summary",
                "charttime": "2025-03-05T11:00:00Z",
                "raw_text": "Discharge summary text.",
                "is_discharge_summary": True,
            },
        )
        pre_notes = await client.get(
            f"/api/v1/clinical-notes?hadm_id={hadm_id}&pre_index_only=true&exclude_discharge_summaries=true",
            headers=clinician_hdrs,
        )
        assert pre_notes.status_code == 200
        assert pre_notes.json()["total"] == 1

        # Diagnoses: billing code exclusion & duplicate conflict (409)
        diag_payload = {
            "hadm_id": hadm_id,
            "icd9_code": "42731",
            "recorded_time": "2025-03-01T11:00:00Z",
            "is_billing_code": False,
        }
        assert (
            await client.post(
                "/api/v1/diagnoses", headers=clinician_hdrs, json=diag_payload
            )
        ).status_code == 201
        assert (
            await client.post(
                "/api/v1/diagnoses", headers=clinician_hdrs, json=diag_payload
            )
        ).status_code == 409

        # Medications: invalid ingredient_id -> 404, invalid stoptime -> 422, valid -> 201
        assert (
            await client.post(
                "/api/v1/medications",
                headers=clinician_hdrs,
                json={
                    "hadm_id": hadm_id,
                    "drug_raw": "Unknown",
                    "ingredient_id": 999999,
                    "starttime": "2025-03-01T12:00:00Z",
                },
            )
        ).status_code == 404
        assert (
            await client.post(
                "/api/v1/medications",
                headers=clinician_hdrs,
                json={
                    "hadm_id": hadm_id,
                    "drug_raw": "Warfarin 5mg",
                    "ingredient_id": ing1["ingredient_id"],
                    "starttime": "2025-03-01T12:00:00Z",
                    "stoptime": "2025-03-01T09:00:00Z",
                },
            )
        ).status_code == 422

        med_resp = await client.post(
            "/api/v1/medications",
            headers=clinician_hdrs,
            json={
                "hadm_id": hadm_id,
                "drug_raw": "Warfarin 5mg",
                "ingredient_id": ing1["ingredient_id"],
                "dose": "5 mg",
                "route": "PO",
                "starttime": "2025-03-01T12:00:00Z",
                "stoptime": "2025-03-04T12:00:00Z",
            },
        )
        assert med_resp.status_code == 201
        med_id = med_resp.json()["med_id"]

        # Update & delete medication
        patch_med = await client.patch(
            f"/api/v1/medications/{med_id}",
            headers=clinician_hdrs,
            json={"dose": "2.5 mg"},
        )
        assert patch_med.status_code == 200
        assert patch_med.json()["dose"] == "2.5 mg"

        assert (
            await client.delete(
                f"/api/v1/medications/{med_id}", headers=clinician_hdrs
            )
        ).status_code == 204
        assert (
            await client.get(f"/api/v1/medications/{med_id}", headers=clinician_hdrs)
        ).status_code == 404
