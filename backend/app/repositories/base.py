"""Generic SQLAlchemy 2.0 repository base class for clean CRUD isolation."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import Base


class BaseRepository[ModelT: Base]:
    """Reusable repository providing typed persistence helpers for a single ORM model."""

    def __init__(self, session: Session, model: type[ModelT]) -> None:
        self.session = session
        self.model = model

    def get_by_id(self, entity_id: int | str) -> ModelT | None:
        """Fetch a single entity by primary key."""
        return self.session.get(self.model, entity_id)

    def list_paginated(self, *, offset: int = 0, limit: int = 50) -> list[ModelT]:
        """List entities with deterministic offset/limit pagination."""
        stmt = select(self.model).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def add(self, instance: ModelT, *, commit: bool = True) -> ModelT:
        """Persist a new ORM instance and optionally commit."""
        self.session.add(instance)
        if commit:
            self.session.commit()
            self.session.refresh(instance)
        else:
            self.session.flush()
        return instance

    def delete(self, instance: ModelT, *, commit: bool = True) -> None:
        """Delete an ORM instance and optionally commit."""
        self.session.delete(instance)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
