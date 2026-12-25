"""HTTP routes for separate user pantry staples management."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, rate_limit_api
from app.models.user import User
from app.schemas.auth import MessageResponse
from app.schemas.inventory import (
    PantryItemCreateRequest,
    PantryItemResponse,
    PantryItemUpdateRequest,
)
from app.services.inventory_service import InventoryService

router = APIRouter(
    prefix="/pantry",
    tags=["Pantry"],
    dependencies=[Depends(rate_limit_api)],
)


@router.get(
    "",
    response_model=list[PantryItemResponse],
    summary="List authenticated user's pantry staples",
)
def list_pantry_items(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[PantryItemResponse]:
    """Return pantry staples kept separate from refrigerator camera detections."""
    return InventoryService(db).list_pantry_items(current_user)


@router.post(
    "",
    response_model=PantryItemResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a pantry staple",
)
def add_pantry_item(
    payload: PantryItemCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> PantryItemResponse:
    """Create a pantry staple belonging to the authenticated user."""
    return InventoryService(db).add_pantry_item(current_user, payload)


@router.patch(
    "/{item_id}",
    response_model=PantryItemResponse,
    summary="Update a pantry staple",
)
def update_pantry_item(
    item_id: int,
    payload: PantryItemUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> PantryItemResponse:
    """Update a user-owned pantry staple."""
    return InventoryService(db).update_pantry_item(current_user, item_id, payload)


@router.delete(
    "/{item_id}",
    response_model=MessageResponse,
    summary="Remove a pantry staple",
)
def delete_pantry_item(
    item_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Delete a user-owned pantry staple."""
    InventoryService(db).delete_pantry_item(current_user, item_id)
    return MessageResponse(detail="Pantry item removed.")
