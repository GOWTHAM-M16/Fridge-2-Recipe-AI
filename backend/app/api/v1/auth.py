"""Thin HTTP routes for registration, login, token refresh, and logout."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_auth, get_db, rate_limit_auth
from app.core.config import Settings
from app.models.user import User
from app.schemas.auth import (
    AuthSessionResponse,
    LogoutRequest,
    MessageResponse,
    RefreshTokenRequest,
    TokenPairResponse,
    UserLoginRequest,
    UserRegisterRequest,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_auth)],
    summary="Register a new user account",
)
def register_user(
    payload: UserRegisterRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AuthSessionResponse:
    """Register a user with Argon2id hashing and return profile + JWT pair."""
    return AuthService(db, settings).register(payload)


@router.post(
    "/login",
    response_model=AuthSessionResponse,
    dependencies=[Depends(rate_limit_auth)],
    summary="Authenticate with email and password",
)
def login_user(
    payload: UserLoginRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AuthSessionResponse:
    """Authenticate credentials and return profile + JWT pair."""
    return AuthService(db, settings).login(payload)


@router.post(
    "/refresh",
    response_model=TokenPairResponse,
    dependencies=[Depends(rate_limit_auth)],
    summary="Rotate refresh token and obtain fresh JWT pair",
)
def refresh_tokens(
    payload: RefreshTokenRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> TokenPairResponse:
    """Exchange a valid unrevoked refresh token for new access and refresh tokens."""
    return AuthService(db, settings).refresh(payload.refresh_token)


@router.post(
    "/logout",
    response_model=MessageResponse,
    summary="Securely logout by revoking active JWT tokens",
)
def logout_user(
    auth: Annotated[tuple[User, dict[str, Any]], Depends(get_current_auth)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    payload: LogoutRequest | None = None,
) -> MessageResponse:
    """Revoke the caller's access token and optional refresh token."""
    user, claims = auth
    AuthService(db, settings).logout(
        user=user,
        access_claims=claims,
        refresh_token=payload.refresh_token if payload else None,
    )
    return MessageResponse(detail="Successfully logged out.")
