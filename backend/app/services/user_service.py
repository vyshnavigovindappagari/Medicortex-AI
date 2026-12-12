"""Admin user-management service for RBAC role assignment and account lifecycle."""

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..core.security import hash_password
from ..models.user import User, UserRole
from ..schemas.user import UserCreate, UserUpdate
from .exceptions import ConflictError, DomainValidationError, NotFoundError


def list_users(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    role: UserRole | None = None,
    is_active: bool | None = None,
) -> tuple[list[User], int]:
    """List users with optional role and active-state filters."""
    stmt = select(User)
    count_stmt = select(func.count()).select_from(User)

    if role is not None:
        stmt = stmt.where(User.role == role.value)
        count_stmt = count_stmt.where(User.role == role.value)
    if is_active is not None:
        stmt = stmt.where(User.is_active == is_active)
        count_stmt = count_stmt.where(User.is_active == is_active)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(User.user_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_user_by_id(db: Session, user_id: int) -> User:
    """Retrieve a user by primary key or raise NotFoundError."""
    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found.")
    return user


def create_user_admin(db: Session, payload: UserCreate) -> User:
    """Create a user with an explicit RBAC role (Admin-only operation)."""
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
        role=payload.role.value,
        is_active=payload.is_active,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Username or email is already registered.") from exc
    db.refresh(user)
    return user


def update_user_admin(
    db: Session, user_id: int, payload: UserUpdate, actor_user_id: int | None = None
) -> User:
    """Update a user's profile, RBAC role, active state, or password."""
    user = get_user_by_id(db, user_id)

    if (
        actor_user_id is not None
        and user.user_id == actor_user_id
        and payload.is_active is False
    ):
        raise DomainValidationError("Administrators cannot deactivate their own account.")

    if payload.email is not None:
        user.email = payload.email
    if payload.full_name is not None:
        user.full_name = payload.full_name
    if payload.role is not None:
        user.role = payload.role.value
    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.password is not None:
        user.hashed_password = hash_password(payload.password)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Email is already registered to another user.") from exc
    db.refresh(user)
    return user
