"""Pydantic schemas for local Qwen2 cooking assistance and follow-up Q&A."""

from typing import Literal

from pydantic import BaseModel, Field


class RecipeAssistRequest(BaseModel):
    """Request payload for grounded Qwen2 recipe explanation or cooking Q&A."""

    scan_id: int | None = None
    include_pantry: bool = True
    mode: Literal["explain", "steps", "substitutions", "qa"] = "explain"
    question: str | None = Field(default=None, max_length=500)


class RecipeAssistResponse(BaseModel):
    """Grounded structured output returned by Qwen2 (or honest fallback)."""

    recipe_id: str
    llm_available: bool
    model_name: str
    mode: str
    summary: str
    step_guidance: list[str]
    substitution_advice: list[str]
    answer: str | None = None
    grounding_warnings: list[str] = Field(default_factory=list)
    confirmed_ingredients_used: list[str] = Field(default_factory=list)
    missing_ingredients: list[str] = Field(default_factory=list)
    generation_ms: float
