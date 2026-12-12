"""Admin-only user management and RBAC role assignment endpoints."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.user import User, UserRole
from ...schemas.common import PaginatedResponse
from ...schemas.user import UserCreate, UserRead, UserUpdate
from ...services import user_service
from ..deps import require_admin

router = APIRouter(prefix="/users", tags=["Users & RBAC"])


@router.get(
    "",
    response_model=PaginatedResponse[UserRead],
    summary="List users (Admin only)",
)
def list_users(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    role: UserRole | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> PaginatedResponse[UserRead]:
    """List application users with optional role and active-status filtering."""
    items, total = user_service.list_users(
        db, limit=limit, offset=offset, role=role, is_active=is_active
    )
    return PaginatedResponse[UserRead](
        items=[UserRead.model_validate(u) for u in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{user_id}",
    response_model=UserRead,
    summary="Get user by ID (Admin only)",
)
def get_user(
    user_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> User:
    """Retrieve a single user account."""
    return user_service.get_user_by_id(db, user_id)


@router.post(
    "",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a user with an explicit role (Admin only)",
)
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> User:
    """Create a privileged or standard user account."""
    return user_service.create_user_admin(db, payload)


@router.patch(
    "/{user_id}",
    response_model=UserRead,
    summary="Update user role, status, or profile (Admin only)",
)
def update_user(
    user_id: int,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_admin),
) -> User:
    """Update a user's RBAC role, active state, profile, or password."""
    return user_service.update_user_admin(
        db, user_id, payload, actor_user_id=current_admin.user_id
    )
