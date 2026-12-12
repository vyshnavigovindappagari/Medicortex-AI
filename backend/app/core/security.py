"""Password hashing and PyJWT access token utilities."""

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from passlib.context import CryptContext

from .config import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class JwtConfigurationError(RuntimeError):
    """Raised when JWT_SECRET_KEY is missing or contains a placeholder."""


class TokenValidationError(ValueError):
    """Raised when a JWT access token is expired, malformed, or invalid."""


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not hashed_password:
        return False
    return pwd_context.verify(plain_password, hashed_password)


def _validated_jwt_secret() -> str:
    """Fetch validated JWT secret from settings without using fallback secrets."""
    try:
        return settings.get_jwt_secret()
    except ValueError as exc:
        raise JwtConfigurationError(str(exc)) from exc


def create_access_token(
    subject: str | int,
    role: str,
    expires_delta: timedelta | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Create a signed JWT access token containing subject, role, and expiration."""
    secret = _validated_jwt_secret()
    now = datetime.now(timezone.utc)
    expire_at = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload: dict[str, Any] = {
        "sub": str(subject),
        "role": role,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expire_at.timestamp()),
    }
    if extra_claims:
        for key, value in extra_claims.items():
            if key not in {"sub", "role", "type", "iat", "exp"}:
                payload[key] = value
    return jwt.encode(payload, secret, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a JWT access token."""
    secret = _validated_jwt_secret()
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["exp", "sub", "role"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenValidationError("Access token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise TokenValidationError("Invalid authentication token.") from exc

    if payload.get("type") != "access":
        raise TokenValidationError("Invalid token type.")
    return payload
