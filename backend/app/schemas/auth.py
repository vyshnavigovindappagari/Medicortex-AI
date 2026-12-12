"""Pydantic v2 schemas for authentication and JWT token responses."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .user import UserRead, validate_email_value, validate_username_value


class RegisterRequest(BaseModel):
    """Public registration payload (role is fixed to Researcher on the backend)."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def check_username(cls, value: str) -> str:
        return validate_username_value(value)

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str) -> str:
        return validate_email_value(value)

    @field_validator("full_name")
    @classmethod
    def check_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be blank.")
        return cleaned


class LoginRequest(BaseModel):
    """Credentials payload for JSON login."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """Bearer access token response with safe user metadata."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserRead
