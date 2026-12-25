"""Repository for revoked JWT tracking."""

from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.auth import RevokedToken
from app.repositories.base import BaseRepository


class TokenRepository(BaseRepository[RevokedToken]):
    """Data-access operations for revoked JWT IDs (`jti`)."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, RevokedToken)

    def is_revoked(self, jti: str) -> bool:
        stmt = select(RevokedToken.id).where(RevokedToken.jti == jti)
        return self.session.scalar(stmt) is not None

    def revoke_token(
        self,
        *,
        jti: str,
        token_type: str,
        user_id: int,
        expires_at: datetime,
    ) -> RevokedToken:
        existing = self.session.scalars(
            select(RevokedToken).where(RevokedToken.jti == jti)
        ).first()
        if existing is not None:
            return existing

        record = RevokedToken(
            jti=jti,
            token_type=token_type,
            user_id=user_id,
            expires_at=expires_at,
        )
        try:
            return self.add(record)
        except IntegrityError:
            self.session.rollback()
            found = self.session.scalars(
                select(RevokedToken).where(RevokedToken.jti == jti)
            ).first()
            if found is not None:
                return found
            raise

    def purge_expired(self) -> int:
        now = datetime.now(UTC)
        stmt = delete(RevokedToken).where(RevokedToken.expires_at < now)
        result = self.session.execute(stmt)
        self.session.commit()
        return int(result.rowcount or 0)
