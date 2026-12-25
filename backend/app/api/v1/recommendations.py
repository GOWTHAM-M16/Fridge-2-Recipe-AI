"""HTTP routes for personalized recipe ranking, ratings, and view tracking."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user, get_db, rate_limit_api
from app.core.config import Settings
from app.models.user import User
from app.schemas.auth import MessageResponse
from app.schemas.recommendation import (
    RateRecipeRequest,
    RecipeRatingResponse,
    RecommendationListResponse,
    RecommendationRequest,
)
from app.services.recommendation_service import RecommendationService

router = APIRouter(
    tags=["Recommendations & Ratings"],
    dependencies=[Depends(rate_limit_api)],
)


def _get_rec_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RecommendationService:
    return RecommendationService(db, settings, request.app.state.ai_registry)


@router.post(
    "/recommendations",
    response_model=RecommendationListResponse,
    summary="Get hybrid personalized recipe recommendations",
)
async def get_personalized_recommendations(
    payload: RecommendationRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[RecommendationService, Depends(_get_rec_service)],
) -> RecommendationListResponse:
    """Rank recipes by ingredient coverage (50%), taste similarity (30%), and ratings (20%)."""
    return await service.get_recommendations(user=current_user, payload=payload)


@router.post(
    "/recipes/{recipe_id}/rate",
    response_model=RecipeRatingResponse,
    summary="Rate (1-5 stars), review, favorite, or dislike a recipe",
)
def rate_recipe(
    recipe_id: str,
    payload: RateRecipeRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[RecommendationService, Depends(_get_rec_service)],
) -> RecipeRatingResponse:
    """Persist user recipe feedback that updates future recommendation ranking."""
    return service.rate_recipe(user=current_user, recipe_id=recipe_id, payload=payload)


@router.post(
    "/recipes/{recipe_id}/view",
    response_model=MessageResponse,
    summary="Record a recipe view event for personalization history",
)
def record_recipe_view(
    recipe_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[RecommendationService, Depends(_get_rec_service)],
) -> MessageResponse:
    """Record that the user inspected this recipe."""
    service.record_view(user=current_user, recipe_id=recipe_id)
    return MessageResponse(detail="Recipe view recorded.")


@router.get(
    "/ratings/me",
    response_model=list[RecipeRatingResponse],
    summary="List authenticated user's recipe ratings with recipe metadata",
)
def list_my_detailed_ratings(
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[RecommendationService, Depends(_get_rec_service)],
) -> list[RecipeRatingResponse]:
    """Return user's ratings hydrated with recipe name, cuisine, and category."""
    return service.list_user_ratings_detailed(current_user)
