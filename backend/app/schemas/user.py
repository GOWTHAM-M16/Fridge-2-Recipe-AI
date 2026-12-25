"""Pydantic schemas for user profile management and private history endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

ALLOWED_DIETARY_TAGS: tuple[str, ...] = (
    "vegetarian",
    "vegan",
    "gluten-free",
    "dairy-free",
    "high-protein",
    "low-sugar",
)


class UserProfileResponse(BaseModel):
    """Publicly safe representation of an authenticated user's profile."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    username: str
    full_name: str | None = None
    is_active: bool
    dietary_preferences: list[str]
    preferred_categories: list[str]
    preferred_prep_time_minutes: int | None = None
    created_at: datetime


class UserProfileUpdateRequest(BaseModel):
    """Validated payload for updating profile fields and saved preferences."""

    full_name: str | None = Field(default=None, max_length=120)
    dietary_preferences: list[
        Literal[
            "vegetarian",
            "vegan",
            "gluten-free",
            "dairy-free",
            "high-protein",
            "low-sugar",
        ]
    ] | None = None
    preferred_categories: list[str] | None = None
    preferred_prep_time_minutes: int | None = Field(default=None, ge=0, le=600)

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("dietary_preferences")
    @classmethod
    def deduplicate_dietary_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return list(dict.fromkeys(value))

    @field_validator("preferred_categories")
    @classmethod
    def normalize_categories(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value if item.strip()]
        return list(dict.fromkeys(cleaned))


class ScanHistoryItemResponse(BaseModel):
    """Summary of a user's stored refrigerator scan."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    image_filename: str
    image_width: int
    image_height: int
    image_format: str
    preprocessing_ms: float | None = None
    detection_ms: float | None = None
    status: str
    created_at: datetime


class RatingHistoryItemResponse(BaseModel):
    """Summary of a user's stored recipe rating or feedback."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    recipe_id: str
    rating: int | None = None
    review_text: str | None = None
    is_favorite: bool
    is_disliked: bool
    created_at: datetime
    updated_at: datetime


class DashboardStatsResponse(BaseModel):
    """Real per-user statistics displayed on the main dashboard."""

    total_scans: int
    detected_ingredients: int
    confirmed_ingredients: int
    available_recipes: int
    recently_cooked_recipes: int
    favorite_recipes: int


class DashboardSummaryResponse(BaseModel):
    """Dashboard overview payload combining user stats and recent scans."""

    stats: DashboardStatsResponse
    recent_scans: list[ScanHistoryItemResponse]


class PaginatedHistoryResponse[ItemT](BaseModel):
    """Standard paginated response wrapper."""

    items: list[ItemT]
    total: int
    offset: int
    limit: int
