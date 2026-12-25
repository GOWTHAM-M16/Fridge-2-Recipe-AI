"""Argon2id password hashing and JWT access/refresh token utilities."""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError

# Explicit Argon2id parameters aligned with OWASP recommendations.
_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

# Precomputed valid Argon2id hash used for constant-time mitigation when user does not exist.
_DUMMY_ARGON2ID_HASH = _PASSWORD_HASHER.hash("dummy-timing-protection-secret")


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    try:
        return bool(_PASSWORD_HASHER.verify(hashed_password, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password() -> None:
    """Run Argon2id verification on a dummy hash to equalize timing on unknown accounts."""
    verify_password("not-the-password", _DUMMY_ARGON2ID_HASH)


def password_needs_rehash(hashed_password: str) -> bool:
    """Return True if the stored Argon2id hash uses outdated cost parameters."""
    try:
        return bool(_PASSWORD_HASHER.check_needs_rehash(hashed_password))
    except InvalidHashError:
        return True


def _build_token_claims(
    *,
    user_id: int,
    token_type: str,
    expires_delta: timedelta,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "sub": str(user_id),
        "type": token_type,
        "jti": uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": now + expires_delta,
    }


def create_access_token(*, user_id: int, settings: Settings) -> tuple[str, dict[str, Any]]:
    """Create a signed JWT access token and return `(encoded_token, claims)`."""
    claims = _build_token_claims(
        user_id=user_id,
        token_type="access",
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    encoded = jwt.encode(
        claims,
        settings.jwt_secret_key,
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded, claims


def create_refresh_token(*, user_id: int, settings: Settings) -> tuple[str, dict[str, Any]]:
    """Create a signed JWT refresh token and return `(encoded_token, claims)`."""
    claims = _build_token_claims(
        user_id=user_id,
        token_type="refresh",
        expires_delta=timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
    )
    encoded = jwt.encode(
        claims,
        settings.jwt_secret_key,
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded, claims


def decode_token(
    token: str,
    *,
    settings: Settings,
    expected_type: str,
) -> dict[str, Any]:
    """Decode and validate signature, expiration, subject, jti, and token type."""
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["sub", "type", "jti", "exp", "iat"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid authentication token.") from exc

    if payload.get("type") != expected_type:
        raise UnauthorizedError("Invalid token type.")

    try:
        int(payload["sub"])
    except (ValueError, TypeError) as exc:
        raise UnauthorizedError("Invalid token subject.") from exc

    return payload
