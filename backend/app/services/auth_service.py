"""Authentication business logic: registration, login, JWT rotation, and logout."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError, UnauthorizedError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    password_needs_rehash,
    verify_dummy_password,
    verify_password,
)
from app.models.user import User
from app.repositories.token_repository import TokenRepository
from app.repositories.user_repository import UserRepository
from app.schemas.auth import (
    AuthSessionResponse,
    TokenPairResponse,
    UserLoginRequest,
    UserRegisterRequest,
)
from app.schemas.user import UserProfileResponse


class AuthService:
    """Service handling user credential authentication and JWT lifecycle."""

    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)
        self.tokens = TokenRepository(session)

    def _issue_token_pair(self, user_id: int) -> TokenPairResponse:
        access_token, _ = create_access_token(user_id=user_id, settings=self.settings)
        refresh_token, _ = create_refresh_token(user_id=user_id, settings=self.settings)
        return TokenPairResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="bearer",
            expires_in=self.settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        )

    def register(self, payload: UserRegisterRequest) -> AuthSessionResponse:
        """Create a new user with Argon2id-hashed password and return initial JWT tokens."""
        if self.users.get_by_email(payload.email) is not None:
            raise ConflictError("An account with this email already exists.")
        if self.users.get_by_username(payload.username) is not None:
            raise ConflictError("This username is already taken.")

        user = User(
            email=payload.email,
            username=payload.username,
            hashed_password=hash_password(payload.password),
            full_name=payload.full_name,
        )
        try:
            created_user = self.users.add(user)
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError("An account with these credentials already exists.") from exc

        tokens = self._issue_token_pair(created_user.id)
        return AuthSessionResponse(
            user=UserProfileResponse.model_validate(created_user),
            tokens=tokens,
        )

    def login(self, payload: UserLoginRequest) -> AuthSessionResponse:
        """Authenticate user credentials and issue fresh access & refresh tokens."""
        user = self.users.get_by_email(payload.email)
        if user is None:
            verify_dummy_password()
            raise UnauthorizedError("Invalid email or password.")

        if not verify_password(payload.password, user.hashed_password):
            raise UnauthorizedError("Invalid email or password.")

        if not user.is_active:
            raise ForbiddenError("Account is disabled.")

        if password_needs_rehash(user.hashed_password):
            user.hashed_password = hash_password(payload.password)
            user = self.users.save_user(user)

        tokens = self._issue_token_pair(user.id)
        return AuthSessionResponse(
            user=UserProfileResponse.model_validate(user),
            tokens=tokens,
        )

    def refresh(self, refresh_token: str) -> TokenPairResponse:
        """Validate a non-revoked refresh token, rotate it, and issue a new pair."""
        claims = decode_token(
            refresh_token,
            settings=self.settings,
            expected_type="refresh",
        )
        jti = str(claims["jti"])
        if self.tokens.is_revoked(jti):
            raise UnauthorizedError("Refresh token has been revoked.")

        user_id = int(claims["sub"])
        user = self.users.get_by_id(user_id)
        if user is None or not user.is_active:
            raise UnauthorizedError("User account is unavailable.")

        exp_ts = float(claims["exp"])
        self.tokens.revoke_token(
            jti=jti,
            token_type="refresh",
            user_id=user.id,
            expires_at=datetime.fromtimestamp(exp_ts, tz=UTC),
        )
        return self._issue_token_pair(user.id)

    def logout(
        self,
        *,
        user: User,
        access_claims: dict[str, Any],
        refresh_token: str | None = None,
    ) -> None:
        """Revoke the active access token and optional refresh token."""
        access_exp = datetime.fromtimestamp(float(access_claims["exp"]), tz=UTC)
        self.tokens.revoke_token(
            jti=str(access_claims["jti"]),
            token_type="access",
            user_id=user.id,
            expires_at=access_exp,
        )

        if refresh_token:
            refresh_claims = decode_token(
                refresh_token,
                settings=self.settings,
                expected_type="refresh",
            )
            if int(refresh_claims["sub"]) != user.id:
                raise ForbiddenError("Cannot revoke another user's token.")
            refresh_exp = datetime.fromtimestamp(float(refresh_claims["exp"]), tz=UTC)
            self.tokens.revoke_token(
                jti=str(refresh_claims["jti"]),
                token_type="refresh",
                user_id=user.id,
                expires_at=refresh_exp,
            )

    def authenticate_access_token(self, token: str) -> tuple[User, dict[str, Any]]:
        """Verify access JWT, check revocation status, and load active User."""
        claims = decode_token(
            token,
            settings=self.settings,
            expected_type="access",
        )
        if self.tokens.is_revoked(str(claims["jti"])):
            raise UnauthorizedError("Access token has been revoked.")

        user = self.users.get_by_id(int(claims["sub"]))
        if user is None:
            raise UnauthorizedError("Authentication user not found.")
        if not user.is_active:
            raise ForbiddenError("Account is disabled.")
        return user, claims
