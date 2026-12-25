"""Inventory confirmation and separate pantry staples business logic."""

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.models.scan import FridgeScan, PantryItem
from app.models.user import User
from app.repositories.pantry_repository import PantryRepository
from app.repositories.scan_repository import ScanRepository
from app.schemas.inventory import (
    PantryItemCreateRequest,
    PantryItemResponse,
    PantryItemUpdateRequest,
    ScanInventoryResponse,
)
from app.schemas.scan import DetectedIngredientResponse
from app.services.user_service import UserService


class InventoryService:
    """Manages confirmed refrigerator ingredients and separate user pantry staples."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.scans = ScanRepository(session)
        self.pantry = PantryRepository(session)

    def _get_owned_scan(self, *, user: User, scan_id: int) -> FridgeScan:
        scan = self.scans.get_scan_with_ingredients(scan_id)
        if scan is None:
            raise NotFoundError("Scan not found.")
        UserService.assert_ownership(
            owner_user_id=scan.user_id,
            current_user_id=user.id,
            resource_name="scan",
        )
        return scan

    def get_scan_inventory(
        self,
        *,
        user: User,
        scan_id: int,
        include_pantry: bool = True,
    ) -> ScanInventoryResponse:
        """Return confirmed vs pending fridge ingredients separately from pantry staples."""
        scan = self._get_owned_scan(user=user, scan_id=scan_id)
        confirmed = [
            DetectedIngredientResponse.model_validate(item)
            for item in scan.ingredients
            if item.is_confirmed and not item.is_rejected
        ]
        pending = [
            DetectedIngredientResponse.model_validate(item)
            for item in scan.ingredients
            if not item.is_confirmed and not item.is_rejected
        ]
        rejected = [
            DetectedIngredientResponse.model_validate(item)
            for item in scan.ingredients
            if item.is_rejected
        ]
        pantry_items = (
            [PantryItemResponse.model_validate(p) for p in self.pantry.list_by_user(user.id)]
            if include_pantry
            else []
        )

        # Only confirmed fridge ingredients (+ available pantry staples) are reliable for matching.
        reliable_names: list[str] = []
        seen: set[str] = set()
        for item in confirmed:
            key = item.name.strip().lower()
            if key and not key.startswith("unknown") and "unrecognized" not in key and key not in seen:
                seen.add(key)
                reliable_names.append(key)
        for p in pantry_items:
            if p.is_available:
                key = p.name.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    reliable_names.append(key)

        return ScanInventoryResponse(
            scan_id=scan.id,
            confirmed_fridge_ingredients=confirmed,
            pending_fridge_ingredients=pending,
            rejected_fridge_ingredients=rejected,
            pantry_staples=pantry_items,
            reliable_ingredient_names=reliable_names,
        )

    def confirm_scan_ingredients(
        self,
        *,
        user: User,
        scan_id: int,
        ingredient_ids: list[int] | None = None,
    ) -> ScanInventoryResponse:
        """Confirm specified (or all non-rejected) ingredients in a user-owned scan."""
        scan = self._get_owned_scan(user=user, scan_id=scan_id)
        target_ids = set(ingredient_ids) if ingredient_ids is not None else None

        for item in scan.ingredients:
            if item.is_rejected:
                continue
            item_key = (item.name or "").strip().lower()
            if item_key.startswith("unknown") or "unrecognized" in item_key:
                continue
            if target_ids is None or item.id in target_ids:
                item.is_confirmed = True
                item.is_uncertain = False
                self.session.add(item)

        self.session.commit()
        return self.get_scan_inventory(user=user, scan_id=scan_id)

    def list_pantry_items(self, user: User) -> list[PantryItemResponse]:
        """Return all pantry staples belonging strictly to `user`."""
        return [PantryItemResponse.model_validate(p) for p in self.pantry.list_by_user(user.id)]

    def add_pantry_item(
        self,
        user: User,
        payload: PantryItemCreateRequest,
    ) -> PantryItemResponse:
        """Create a pantry staple for `user`."""
        existing = self.pantry.get_by_user_and_name(user.id, payload.name)
        if existing is not None:
            raise ConflictError(f"Pantry item '{payload.name}' already exists.")

        item = PantryItem(
            user_id=user.id,
            name=payload.name,
            quantity=payload.quantity,
            unit=payload.unit,
            is_available=payload.is_available,
        )
        try:
            saved = self.pantry.add(item)
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError(f"Pantry item '{payload.name}' already exists.") from exc
        return PantryItemResponse.model_validate(saved)

    def update_pantry_item(
        self,
        user: User,
        item_id: int,
        payload: PantryItemUpdateRequest,
    ) -> PantryItemResponse:
        """Update a user-owned pantry staple."""
        item = self.pantry.get_by_id(item_id)
        if item is None:
            raise NotFoundError("Pantry item not found.")
        UserService.assert_ownership(
            owner_user_id=item.user_id,
            current_user_id=user.id,
            resource_name="pantry item",
        )

        fields = payload.model_fields_set
        if "name" in fields and payload.name is not None:
            if payload.name != item.name and self.pantry.get_by_user_and_name(
                user.id, payload.name
            ):
                raise ConflictError(f"Pantry item '{payload.name}' already exists.")
            item.name = payload.name
        if "quantity" in fields:
            item.quantity = payload.quantity
        if "unit" in fields:
            item.unit = payload.unit
        if "is_available" in fields and payload.is_available is not None:
            item.is_available = payload.is_available

        saved = self.pantry.save_item(item)
        return PantryItemResponse.model_validate(saved)

    def delete_pantry_item(self, user: User, item_id: int) -> None:
        """Delete a user-owned pantry staple."""
        item = self.pantry.get_by_id(item_id)
        if item is None:
            raise NotFoundError("Pantry item not found.")
        UserService.assert_ownership(
            owner_user_id=item.user_id,
            current_user_id=user.id,
            resource_name="pantry item",
        )
        self.pantry.delete(item)
