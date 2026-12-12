"""Unit tests for password hashing, PyJWT validation, and safe JWT config checks."""

from datetime import timedelta

import jwt
import pytest

from backend.app.core.config import Settings, settings
from backend.app.core.security import (
    JwtConfigurationError,
    TokenValidationError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.app.models.user import User, UserRole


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
