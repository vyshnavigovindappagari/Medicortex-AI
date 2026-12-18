"""Unit tests for password hashing, PyJWT validation, and safe JWT config checks."""

from collections.abc import Generator
from datetime import timedelta

import httpx
import jwt
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.core.config import Settings, settings
from backend.app.core.database import Base, get_db
from backend.app.core.security import (
    JwtConfigurationError,
    TokenValidationError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.app.main import app
from backend.app.models.user import User, UserRole
from scripts.bootstrap_admin import AdminBootstrapError, bootstrap_initial_admin


def test_password_hashing_and_verification() -> None:
    """Verify bcrypt hashing and verification reject mismatches cleanly."""
    hashed = hash_password("ClinicianPass!2026")
    assert hashed != "ClinicianPass!2026"
    assert verify_password("ClinicianPass!2026", hashed) is True
    assert verify_password("WrongPassword!2026", hashed) is False
    assert verify_password("", hashed) is False


def test_jwt_create_decode_and_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify JWT creation, decoding, expired rejection, and tampered rejection."""
    test_secret = "unit-test-only-jwt-secret-key-32bytes-minimum"
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", test_secret)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")

    token = create_access_token(
        subject=42,
        role=UserRole.CLINICIAN.value,
        expires_delta=timedelta(minutes=15),
    )
    payload = decode_access_token(token)
    assert payload["sub"] == "42"
    assert payload["role"] == "clinician"
    assert payload["type"] == "access"

    expired_token = create_access_token(
        subject=42,
        role=UserRole.CLINICIAN.value,
        expires_delta=timedelta(seconds=-10),
    )
    with pytest.raises(TokenValidationError, match="expired"):
        decode_access_token(expired_token)

    with pytest.raises(TokenValidationError):
        decode_access_token(token + "tampered")

    wrong_type_token = jwt.encode(
        {"sub": "42", "role": "clinician", "type": "refresh", "exp": 9999999999},
        test_secret,
        algorithm="HS256",
    )
    with pytest.raises(TokenValidationError, match="type"):
        decode_access_token(wrong_type_token)


def test_missing_or_placeholder_jwt_secret_fails_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JWT_SECRET_KEY never falls back to a hardcoded secret."""
    for bad_secret in ("", "   ", "CHANGE_ME_TO_A_SECURE_RANDOM_HEX_STRING"):
        cfg = Settings(_env_file=None, JWT_SECRET_KEY=bad_secret)
        with pytest.raises(JwtConfigurationError):
            monkeypatch.setattr(settings, "JWT_SECRET_KEY", cfg.JWT_SECRET_KEY)
            create_access_token(subject=1, role=UserRole.RESEARCHER.value)


def test_user_repr_never_exposes_password_hash() -> None:
    """Ensure User.__repr__ omits hashed_password."""
    user = User(
        user_id=7,
        username="dr_tester",
        email="dr_tester@example.org",
        full_name="Dr Tester",
        hashed_password="$2b$12$FAKEHASHSHOULDNOTAPPEAR",
        role=UserRole.CLINICIAN.value,
        is_active=True,
    )
    rendered = repr(user)
    assert "FAKEHASHSHOULDNOTAPPEAR" not in rendered
    assert "dr_tester" in rendered


@pytest.fixture()
def sqlite_auth_db(monkeypatch: pytest.MonkeyPatch) -> Generator[Session, None, None]:
    """Provide an isolated in-memory SQLite session translating schemas for offline RBAC API tests."""
    test_secret = "unit-test-only-jwt-secret-key-32bytes-minimum"
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", test_secret)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", 60)

    sqlite_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        execution_options={"schema_translate_map": {"public": None, "ehr": None, "safety": None}},
    )
    Base.metadata.create_all(bind=sqlite_engine, tables=[User.__table__])
    session = Session(bind=sqlite_engine, expire_on_commit=False)

    def _override_get_db() -> Generator[Session, None, None]:
        yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session
    finally:
        app.dependency_overrides.clear()
        session.close()
        sqlite_engine.dispose()


def test_admin_bootstrap_cli_security_and_no_silent_elevation(
    sqlite_auth_db: Session,
) -> None:
    """Verify Admin bootstrap creates admin safely, stays idempotent, and never elevates non-admins."""
    admin, created = bootstrap_initial_admin(
        sqlite_auth_db,
        username="sys_admin",
        email="admin@medicortex.test",
        full_name="System Admin",
        password="AdminStrongPassword!9",
    )
    assert created is True
    assert admin.role == UserRole.ADMIN.value
    assert admin.is_active is True
    assert verify_password("AdminStrongPassword!9", admin.hashed_password)

    # Second run is idempotent
    same_admin, created_again = bootstrap_initial_admin(
        sqlite_auth_db,
        username="sys_admin",
        email="admin@medicortex.test",
        full_name="System Admin",
        password="AdminStrongPassword!9",
    )
    assert created_again is False
    assert same_admin.user_id == admin.user_id

    # Weak or placeholder password rejected
    with pytest.raises(AdminBootstrapError):
        bootstrap_initial_admin(
            sqlite_auth_db,
            username="bad_admin",
            email="bad@medicortex.test",
            full_name="Bad Admin",
            password="CHANGE_ME_PASSWORD",
        )

    # Existing researcher cannot be silently elevated
    researcher = User(
        username="res_user",
        email="res@medicortex.test",
        full_name="Researcher User",
        hashed_password=hash_password("ResPass!123"),
        role=UserRole.RESEARCHER.value,
        is_active=True,
    )
    sqlite_auth_db.add(researcher)
    sqlite_auth_db.commit()

    with pytest.raises(AdminBootstrapError, match="silently elevate"):
        bootstrap_initial_admin(
            sqlite_auth_db,
            username="res_user",
            email="res@medicortex.test",
            full_name="Researcher User",
            password="AnotherPassword!123",
        )


@pytest.mark.anyio
async def test_role_based_login_provisioning_and_jwt_tampering(
    sqlite_auth_db: Session,
) -> None:
    """Verify common login for all 3 roles, Admin clinician provisioning, RBAC 403s, and JWT checks."""
    bootstrap_initial_admin(
        sqlite_auth_db,
        username="admin_root",
        email="admin@hospital.test",
        full_name="Admin Root",
        password="AdminRootPassword!1",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Public registration always creates Researcher and rejects explicit role
        bad_reg = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "pub_clin",
                "email": "pub_clin@hospital.test",
                "full_name": "Public Clin",
                "password": "Password123!",
                "role": "clinician",
            },
        )
        assert bad_reg.status_code == 422

        reg_res = await client.post(
            "/api/v1/auth/register",
            json={
                "username": "pub_researcher",
                "email": "pub_res@hospital.test",
                "full_name": "Public Researcher",
                "password": "ResPassword123!",
            },
        )
        assert reg_res.status_code == 201
        assert reg_res.json()["role"] == "researcher"
        assert "hashed_password" not in reg_res.json()

        # 2. Invalid credentials rejected
        bad_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "admin_root", "password": "WrongPassword!"},
        )
        assert bad_login.status_code == 401

        # 3. Admin login succeeds through common /auth/login
        admin_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "admin_root", "password": "AdminRootPassword!1"},
        )
        assert admin_login.status_code == 200
        assert admin_login.json()["user"]["role"] == "admin"
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

        # 4. Admin creates a Clinician account via /api/v1/users
        clin_create = await client.post(
            "/api/v1/users",
            headers=admin_headers,
            json={
                "username": "dr_clinician",
                "email": "dr_clinician@hospital.test",
                "full_name": "Dr. Clinician",
                "password": "ClinPassword123!",
                "role": "clinician",
            },
        )
        assert clin_create.status_code == 201
        assert clin_create.json()["role"] == "clinician"
        assert "hashed_password" not in clin_create.json()

        # 5. Researcher and Clinician login via the same common /auth/login endpoint
        res_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "pub_researcher", "password": "ResPassword123!"},
        )
        assert res_login.status_code == 200
        assert res_login.json()["user"]["role"] == "researcher"
        res_headers = {"Authorization": f"Bearer {res_login.json()['access_token']}"}

        clin_login = await client.post(
            "/api/v1/auth/login",
            json={"username": "dr_clinician", "password": "ClinPassword123!"},
        )
        assert clin_login.status_code == 200
        assert clin_login.json()["user"]["role"] == "clinician"
        clin_headers = {"Authorization": f"Bearer {clin_login.json()['access_token']}"}

        # 6. Researcher & Clinician blocked from Admin user management
        for non_admin_hdrs in (res_headers, clin_headers):
            assert (await client.get("/api/v1/users", headers=non_admin_hdrs)).status_code == 403
            assert (
                await client.post(
                    "/api/v1/users",
                    headers=non_admin_hdrs,
                    json={
                        "username": "blocked_user",
                        "email": "blocked@hospital.test",
                        "full_name": "Blocked",
                        "password": "Password123!",
                        "role": "clinician",
                    },
                )
            ).status_code == 403

        # 7. JWT signature tampering and role claim mismatch are rejected (401)
        res_token = res_login.json()["access_token"]
        assert (
            await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {res_token}x"})
        ).status_code == 401

        res_id = res_login.json()["user"]["user_id"]
        escalated_claim_token = create_access_token(subject=res_id, role="admin")
        mismatch_resp = await client.get(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {escalated_claim_token}"},
        )
        assert mismatch_resp.status_code == 401
        assert "does not match" in mismatch_resp.json()["detail"].lower()
