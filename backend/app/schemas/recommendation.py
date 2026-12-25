"""Pydantic schemas for hybrid personalized recommendations and 1-5 star ratings."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.recipe import RecipeMatchResponse


class RateRecipeRequest(BaseModel):
    """Submit or update a 1-5 star rating, review, favorite, or dislike."""

    rating: int | None = Field(default=None, ge=1, le=5)
    review_text: str | None = Field(default=None, max_length=1000)
    is_favorite: bool | None = None
    is_disliked: bool | None = None


class RecipeRatingResponse(BaseModel):
    """Saved per-user recipe rating and feedback metadata."""

    id: int
    user_id: int
    recipe_id: str
    recipe_name: str
    recipe_cuisine: str
    recipe_category: str
    rating: int | None = None
    review_text: str | None = None
    is_favorite: bool
    is_disliked: bool
    created_at: datetime
    updated_at: datetime


class RecommendationRequest(BaseModel):
    """Request parameters for personalized hybrid recipe recommendations."""

    scan_id: int | None = None
    ingredients: list[str] = Field(default_factory=list)
    include_pantry: bool = True
    dietary_filters: list[
        Literal[
            "vegetarian",
            "vegan",
            "gluten-free",
            "dairy-free",
            "high-protein",
            "low-sugar",
        ]
    ] = Field(default_factory=list)
    category: str | None = None
    cuisine: str | None = None
    max_total_time: int | None = Field(default=None, ge=1, le=600)
    match_status_filter: Literal["CAN_MAKE_NOW", "ALMOST_READY", "ALTERNATIVE_RECIPE"] | None = (
        None
    )
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=24, ge=1, le=200)


class RankedRecipeResponse(BaseModel):
    """Recipe match augmented with hybrid personalization score breakdown."""

    match: RecipeMatchResponse
    hybrid_score: float
    ingredient_score: float
    similarity_score: float
    rating_score: float
    user_rating: int | None = None
    is_favorite: bool = False
    is_disliked: bool = False
    recommendation_reason: str


class RecommendationListResponse(BaseModel):
    """Personalized recommendation feed with honest cold-start disclosure."""

    personalization_mode: Literal["personalized", "cold_start_fallback"]
    history_signals_count: int
    weights: dict[str, float]
    used_ingredients: list[str]
    retrieval_ms: float
    total: int
    offset: int
    limit: int
    counts_by_status: dict[str, int]
    items: list[RankedRecipeResponse]
