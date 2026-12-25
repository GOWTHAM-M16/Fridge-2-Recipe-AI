"""HTTP routes for the Cook-Along step-by-step assistant and cooking history."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user, get_db, rate_limit_api
from app.core.config import Settings
from app.models.user import User
from app.schemas.cook_along import (
    CookAlongCompleteRequest,
    CookAlongProgressRequest,
    CookAlongSessionResponse,
    CookingHistoryItemResponse,
)
from app.services.cook_along_service import CookAlongService

router = APIRouter(
    prefix="/cook-along",
    tags=["Cook-Along"],
    dependencies=[Depends(rate_limit_api)],
)


def _get_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> CookAlongService:
    return CookAlongService(db, settings, request.app.state.ai_registry)


@router.get(
    "/history",
    response_model=list[CookingHistoryItemResponse],
    summary="List authenticated user's cooking and Cook-Along history",
)
def list_cooking_history(
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[CookAlongService, Depends(_get_service)],
) -> list[CookingHistoryItemResponse]:
    """Return cooking sessions belonging strictly to the authenticated user."""
    return service.list_cooking_history(current_user)


@router.post(
    "/{recipe_id}/start",
    response_model=CookAlongSessionResponse,
    summary="Start or resume a Cook-Along session for a recipe",
)
def start_cook_along(
    recipe_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[CookAlongService, Depends(_get_service)],
) -> CookAlongSessionResponse:
    """Start or resume Cook-Along step tracking."""
    return service.start_or_resume(user=current_user, recipe_id=recipe_id)


@router.patch(
    "/{recipe_id}/progress",
    response_model=CookAlongSessionResponse,
    summary="Update current Cook-Along step and completed steps",
)
def update_cook_along_progress(
    recipe_id: str,
    payload: CookAlongProgressRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[CookAlongService, Depends(_get_service)],
) -> CookAlongSessionResponse:
    """Persist current step index and completed steps."""
    return service.update_progress(user=current_user, recipe_id=recipe_id, payload=payload)


@router.post(
    "/{recipe_id}/complete",
    response_model=CookAlongSessionResponse,
    summary="Complete Cook-Along cooking session and optionally submit rating",
)
def complete_cook_along(
    recipe_id: str,
    payload: CookAlongCompleteRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[CookAlongService, Depends(_get_service)],
) -> CookAlongSessionResponse:
    """Mark recipe cooked and save optional 1-5 star rating."""
    return service.complete_session(user=current_user, recipe_id=recipe_id, payload=payload)
