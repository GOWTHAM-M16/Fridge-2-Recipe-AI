"""Phase 3 unit tests: Argon2id hashing, JWT validation, rate limiting, and schemas."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.schemas.auth import UserRegisterRequest


def test_argon2id_password_hashing_and_verification() -> None:
    """Verify passwords use Argon2id hashes and verify accurately."""
    plain = "FridgeSafe123"
    hashed = hash_password(plain)

    assert hashed != plain
    assert hashed.startswith("$argon2id$")
    assert verify_password(plain, hashed) is True
    assert verify_password("WrongPass123", hashed) is False
    assert verify_password(plain, "not-a-valid-hash") is False


def test_jwt_access_and_refresh_token_validation() -> None:
    """Verify JWT token creation, type enforcement, and expiration rejection."""
    settings = Settings(SECRET_KEY="x" * 48)
    access_token, access_claims = create_access_token(user_id=42, settings=settings)
    refresh_token, refresh_claims = create_refresh_token(user_id=42, settings=settings)

    assert access_claims["type"] == "access"
    assert refresh_claims["type"] == "refresh"
    assert access_claims["jti"] != refresh_claims["jti"]

    decoded_access = decode_token(access_token, settings=settings, expected_type="access")
    assert decoded_access["sub"] == "42"

    # Refresh token must not be accepted as an access token
    with pytest.raises(UnauthorizedError):
        decode_token(refresh_token, settings=settings, expected_type="access")

    # Tampered token must fail
    with pytest.raises(UnauthorizedError):
        decode_token(access_token + "tamper", settings=settings, expected_type="access")

    # Expired token must fail
    expired_token = jwt.encode(
        {
            "sub": "42",
            "type": "access",
            "jti": "expired-jti",
            "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
            "exp": datetime.now(UTC) - timedelta(hours=1),
        },
        settings.jwt_secret_key,
        algorithm=settings.JWT_ALGORITHM,
    )
    with pytest.raises(UnauthorizedError):
        decode_token(expired_token, settings=settings, expected_type="access")


def test_sliding_window_rate_limiter_enforces_limit() -> None:
    """Verify sliding-window rate limiter blocks requests past threshold."""
    limiter = SlidingWindowRateLimiter(window_seconds=60)
    assert limiter.check("auth:127.0.0.1", limit=2) == (True, 0)
    assert limiter.check("auth:127.0.0.1", limit=2) == (True, 0)
    allowed, retry_after = limiter.check("auth:127.0.0.1", limit=2)
    assert allowed is False
    assert retry_after >= 1


def test_user_register_schema_normalizes_and_validates_strength() -> None:
    """Verify registration schema normalizes identifiers and rejects weak passwords."""
    req = UserRegisterRequest(
        email="  Chef.Test@Example.COM ",
        username="Chef_User1",
        password="Password123",
        full_name="  Chef Test  ",
    )
    assert req.email == "chef.test@example.com"
    assert req.username == "chef_user1"
    assert req.full_name == "Chef Test"

    with pytest.raises(ValidationError):
        UserRegisterRequest(email="chef@example.com", username="chef", password="onlyletters")

    with pytest.raises(ValidationError):
        UserRegisterRequest(email="chef@example.com", username="bad-name!", password="Password123")
