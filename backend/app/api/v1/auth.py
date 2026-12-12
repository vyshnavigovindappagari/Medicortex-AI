"""Authentication endpoints for registration, login, and current-user profile."""

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from ...core.config import settings
from ...core.database import get_db
from ...models.user import User
from ...schemas.auth import LoginRequest, RegisterRequest, TokenResponse
from ...schemas.user import UserRead
from ...services import auth_service
from ..deps import get_current_active_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new public researcher account",
)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> User:
    """Register a new account (always assigned the Researcher role)."""
    return auth_service.register_public_user(db, payload)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate with JSON credentials and obtain a JWT access token",
)
def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Authenticate user credentials and return a signed Bearer JWT."""
    user, token = auth_service.authenticate_user(db, payload.username, payload.password)
    return TokenResponse(
        access_token=token,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user=UserRead.model_validate(user),
    )


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="OAuth2 password-flow token endpoint (used by Swagger UI)",
)
def login_oauth2_form(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Authenticate OAuth2 form credentials and return a signed Bearer JWT."""
    user, token = auth_service.authenticate_user(
        db, form_data.username, form_data.password
    )
    return TokenResponse(
        access_token=token,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user=UserRead.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserRead,
    summary="Get the currently authenticated active user",
)
def read_current_user(
    current_user: User = Depends(get_current_active_user),
) -> User:
    """Return the authenticated user's profile without password hashes."""
    return current_user
