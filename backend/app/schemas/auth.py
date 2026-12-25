"""Pydantic schemas for registration, login, token refresh, and logout."""

import re

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.schemas.user import UserProfileResponse

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]{3,32}$")


def validate_password_strength(password: str) -> str:
    """Enforce baseline password complexity without arbitrary weird-char bans."""
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        raise ValueError("Password must include at least one letter and one digit.")
    return password


class UserRegisterRequest(BaseModel):
    """Validated user registration payload."""

    email: EmailStr
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("username")
    @classmethod
    def normalize_username(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not USERNAME_PATTERN.match(cleaned):
            raise ValueError(
                "Username must be 3-32 characters containing only letters, digits, and underscores."
            )
        return cleaned

    @field_validator("password")
    @classmethod
    def check_password_strength(cls, value: str) -> str:
        return validate_password_strength(value)

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UserLoginRequest(BaseModel):
    """Validated login request payload."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class TokenPairResponse(BaseModel):
    """JWT access and refresh token pair."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class AuthSessionResponse(BaseModel):
    """Authenticated user profile paired with issued JWT tokens."""

    user: UserProfileResponse
    tokens: TokenPairResponse


class RefreshTokenRequest(BaseModel):
    """Payload to exchange a valid refresh token for a fresh token pair."""

    refresh_token: str = Field(min_length=1)


class LogoutRequest(BaseModel):
    """Optional refresh token included alongside the Authorization bearer token on logout."""

    refresh_token: str | None = None


class PasswordChangeRequest(BaseModel):
    """Validated password change payload."""

    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_new_password(cls, value: str) -> str:
        return validate_password_strength(value)


class MessageResponse(BaseModel):
    """Simple confirmation payload."""

    detail: str
