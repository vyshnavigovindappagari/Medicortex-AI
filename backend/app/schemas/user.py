"""Pydantic v2 schemas for user management and RBAC."""

from datetime import datetime
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models.user import UserRole

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")


def validate_email_value(value: str) -> str:
    """Validate and normalize email string without requiring email-validator."""
    cleaned = value.strip().lower()
    if not EMAIL_PATTERN.match(cleaned):
        raise ValueError("Invalid email address format.")
    return cleaned


def validate_username_value(value: str) -> str:
    """Validate username characters and length."""
    cleaned = value.strip()
    if not USERNAME_PATTERN.match(cleaned):
        raise ValueError(
            "Username must be 3-64 characters and contain only letters, digits, '.', '_', or '-'."
        )
    return cleaned


class UserRead(BaseModel):
    """Public-safe user representation (never includes hashed_password)."""

    model_config = ConfigDict(from_attributes=True)

    user_id: int
    username: str
    email: str
    full_name: str
    role: UserRole
    is_active: bool
    created_at: datetime
    updated_at: datetime


class UserCreate(BaseModel):
    """Admin-only schema to create a user with an explicit role."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    role: UserRole = UserRole.RESEARCHER
    is_active: bool = True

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


class UserUpdate(BaseModel):
    """Admin-only schema to update user profile, role, active state, or password."""

    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(default=None, min_length=5, max_length=255)
    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    role: UserRole | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str | None) -> str | None:
        return validate_email_value(value) if value is not None else None

    @field_validator("full_name")
    @classmethod
    def check_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be blank.")
        return cleaned
