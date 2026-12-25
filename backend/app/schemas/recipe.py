"""Pydantic schemas for recipe catalog, dietary filters, and ingredient matching."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RecipeIngredientSchema(BaseModel):
    """Structured recipe ingredient entry."""

    name: str
    quantity: float | str
    unit: str
    optional: bool = False
    substitutions: list[str] = Field(default_factory=list)


class RecipeSummaryResponse(BaseModel):
    """Recipe card metadata returned by catalog, search, and match endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str
    image_url: str | None = None
    category: str
    cuisine: str
    prep_time_minutes: int
    cook_time_minutes: int
    total_time_minutes: int
    difficulty: str
    dietary_tags: list[str]
    nutrition_status: Literal["available", "unavailable"]
    nutrition: dict[str, Any] | None = None
    average_rating: float | None = None
    rating_count: int = 0


class RecipeDetailResponse(RecipeSummaryResponse):
    """Full recipe details including ingredient quantities and instructions."""

    ingredients: list[RecipeIngredientSchema]
    instructions: list[str]


class SubstitutionMatchResponse(BaseModel):
    """Validated substitution supported directly by recipe dataset rules."""

    missing_ingredient: str
    substitute_with: str


class RecipeMatchResponse(BaseModel):
    """Ingredient-based recipe match classification and availability metrics."""

    recipe: RecipeSummaryResponse
    match_status: Literal["CAN_MAKE_NOW", "ALMOST_READY", "ALTERNATIVE_RECIPE"]
    coverage_percent: float
    matched_ingredients: list[str]
    missing_ingredients: list[str]
    substitutions_available: list[SubstitutionMatchResponse] = Field(default_factory=list)
    is_fully_cookable: bool
    recommendation_reason: str


class RecipeMatchRequest(BaseModel):
    """Request payload for matching recipes against confirmed user ingredients."""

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


class RecipeMatchListResponse(BaseModel):
    """Paginated recipe match results along with the reliable inventory used."""

    used_ingredients: list[str]
    total: int
    offset: int
    limit: int
    counts_by_status: dict[str, int]
    items: list[RecipeMatchResponse]


class SemanticRecipeHitResponse(BaseModel):
    """Semantic vector search match paired with cosine similarity score."""

    recipe: RecipeSummaryResponse
    similarity_score: float


class SemanticSearchResponse(BaseModel):
    """Result returned by semantic search or similar-recipe lookup."""

    query: str
    retrieval_ms: float
    items: list[SemanticRecipeHitResponse]


class VectorSyncResponse(BaseModel):
    """Result of syncing recipe embeddings into ChromaDB."""

    upserted: int
    deleted: int
    skipped: int
