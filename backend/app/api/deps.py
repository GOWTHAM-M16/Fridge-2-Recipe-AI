"""FastAPI dependency injection utilities for DB sessions, auth, and rate limiting."""

from collections.abc import Generator
from typing import Annotated, Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import RateLimitExceededError, UnauthorizedError
from app.core.rate_limit import SlidingWindowRateLimiter, extract_client_ip
from app.models.user import User
from app.services.auth_service import AuthService

bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to app.state or fallback to cached Settings."""
    return getattr(request.app.state, "settings", None) or get_settings()


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy Session bound to the application's session factory."""
    session_factory = request.app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def rate_limit_auth(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> None:
    """Apply per-IP sliding-window rate limiting to authentication endpoints."""
    limiter: SlidingWindowRateLimiter = request.app.state.auth_rate_limiter
    client_ip = extract_client_ip(request)
    allowed, retry_after = limiter.check(
        f"auth:{client_ip}",
        limit=settings.AUTH_RATE_LIMIT_PER_MINUTE,
    )
    if not allowed:
        raise RateLimitExceededError(retry_after)


def rate_limit_api(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> None:
    """Apply per-IP sliding-window rate limiting to general API endpoints."""
    limiter: SlidingWindowRateLimiter = request.app.state.api_rate_limiter
    client_ip = extract_client_ip(request)
    allowed, retry_after = limiter.check(
        f"api:{client_ip}",
        limit=settings.RATE_LIMIT_PER_MINUTE,
    )
    if not allowed:
        raise RateLimitExceededError(retry_after)


def get_current_auth(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> tuple[User, dict[str, Any]]:
    """Authenticate Bearer JWT access token and return `(User, claims)`."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Authentication credentials were not provided.")

    auth_service = AuthService(db, settings)
    return auth_service.authenticate_access_token(credentials.credentials)


def get_current_user(
    auth: Annotated[tuple[User, dict[str, Any]], Depends(get_current_auth)],
) -> User:
    """Return the authenticated active User."""
    user, _ = auth
    return user
