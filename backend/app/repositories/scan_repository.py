"""Repository for refrigerator scans and detected ingredient records."""

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.scan import DetectedIngredient, FridgeScan
from app.repositories.base import BaseRepository


class ScanRepository(BaseRepository[FridgeScan]):
    """Data-access operations for FridgeScan and DetectedIngredient entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, FridgeScan)

    def get_scan_with_ingredients(self, scan_id: int) -> FridgeScan | None:
        stmt = (
            select(FridgeScan)
            .options(selectinload(FridgeScan.ingredients))
            .where(FridgeScan.id == scan_id)
        )
        return self.session.scalars(stmt).first()

    def create_scan_with_ingredients(
        self,
        *,
        scan: FridgeScan,
        ingredients: list[DetectedIngredient],
    ) -> FridgeScan:
        self.session.add(scan)
        self.session.flush()
        for item in ingredients:
            item.scan_id = scan.id
            self.session.add(item)
        self.session.commit()
        self.session.refresh(scan)
        return self.get_scan_with_ingredients(scan.id) or scan

    def get_ingredient_by_id(self, ingredient_id: int) -> DetectedIngredient | None:
        return self.session.get(DetectedIngredient, ingredient_id)

    def add_ingredient(self, ingredient: DetectedIngredient) -> DetectedIngredient:
        self.session.add(ingredient)
        self.session.commit()
        self.session.refresh(ingredient)
        return ingredient

    def save_ingredient(self, ingredient: DetectedIngredient) -> DetectedIngredient:
        self.session.add(ingredient)
        self.session.commit()
        self.session.refresh(ingredient)
        return ingredient

    def delete_ingredient(self, ingredient: DetectedIngredient) -> None:
        self.session.delete(ingredient)
        self.session.commit()

    def save_scan(self, scan: FridgeScan) -> FridgeScan:
        self.session.add(scan)
        self.session.commit()
        self.session.refresh(scan)
        return self.get_scan_with_ingredients(scan.id) or scan
