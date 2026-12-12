"""Authentication service handling public registration and JWT login."""

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from ..models.user import User, UserRole
from ..schemas.auth import RegisterRequest
from .exceptions import AuthenticationError, ConflictError, InactiveAccountError


def register_public_user(db: Session, payload: RegisterRequest) -> User:
    """Register a new user publicly with the least-privilege Researcher role."""
    existing = db.execute(
        select(User).where(
            or_(User.username == payload.username, User.email == payload.email)
        )
    ).scalar_one_or_none()
    if existing is not None:
        if existing.username == payload.username:
            raise ConflictError("Username is already registered.")
        raise ConflictError("Email is already registered.")

    user = User(
        username=payload.username,
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role=UserRole.RESEARCHER.value,
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Username or email is already registered.") from exc
    db.refresh(user)
    return user


def authenticate_user(
    db: Session, username_or_email: str, password: str
) -> tuple[User, str]:
    """Verify credentials, enforce active status, and issue a JWT access token."""
    lookup = username_or_email.strip()
    user = db.execute(
        select(User).where(
            or_(User.username == lookup, User.email == lookup.lower())
        )
    ).scalar_one_or_none()

    if user is None or not verify_password(password, user.hashed_password):
        raise AuthenticationError("Invalid username or password.")

    if not user.is_active:
        raise InactiveAccountError("User account is inactive.")

    access_token = create_access_token(subject=user.user_id, role=user.role)
    return user, access_token
