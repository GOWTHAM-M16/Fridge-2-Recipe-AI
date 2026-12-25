"""Pydantic schemas for step-by-step Cook-Along session tracking."""

from datetime import datetime

from pydantic import BaseModel, Field


class CookAlongSessionResponse(BaseModel):
    """Persisted Cook-Along progress and parsed step timers."""

    activity_id: int
    recipe_id: str
    recipe_name: str
    activity_type: str
    current_step: int
    total_steps: int
    completed_steps: list[int]
    suggested_step_timers_seconds: list[int | None]
    updated_at: datetime


class CookAlongProgressRequest(BaseModel):
    """Update active Cook-Along step index and completed step checkboxes."""

    current_step: int = Field(ge=0)
    completed_steps: list[int] = Field(default_factory=list)


class CookAlongCompleteRequest(BaseModel):
    """Complete a Cook-Along session and optionally submit a 1-5 star rating."""

    completed_steps: list[int] | None = None
    rating: int | None = Field(default=None, ge=1, le=5)
    review_text: str | None = Field(default=None, max_length=1000)


class CookingHistoryItemResponse(BaseModel):
    """Hydrated cooking activity item for user history views."""

    activity_id: int
    recipe_id: str
    recipe_name: str
    activity_type: str
    current_step: int | None = None
    completed_steps: list[int]
    updated_at: datetime
