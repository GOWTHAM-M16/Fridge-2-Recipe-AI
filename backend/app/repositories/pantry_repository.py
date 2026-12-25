"""Repository for user-scoped pantry staple records."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.scan import PantryItem
from app.repositories.base import BaseRepository


class PantryRepository(BaseRepository[PantryItem]):
    """Data-access operations for PantryItem kept separate from fridge scans."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, PantryItem)

    def list_by_user(self, user_id: int) -> list[PantryItem]:
        stmt = (
            select(PantryItem)
            .where(PantryItem.user_id == user_id)
            .order_by(PantryItem.name.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_by_user_and_name(self, user_id: int, name: str) -> PantryItem | None:
        stmt = select(PantryItem).where(
            PantryItem.user_id == user_id,
            PantryItem.name == name.strip().lower(),
        )
        return self.session.scalars(stmt).first()

    def save_item(self, item: PantryItem) -> PantryItem:
        self.session.add(item)
        self.session.commit()
        self.session.refresh(item)
        return item
