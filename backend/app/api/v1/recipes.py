"""HTTP routes for recipe catalog, matching, and ChromaDB semantic retrieval."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, rate_limit_api
from app.core.exceptions import NotFoundError
from app.models.user import User
from app.schemas.assistant import RecipeAssistRequest, RecipeAssistResponse
from app.schemas.recipe import (
    RecipeDetailResponse,
    RecipeMatchListResponse,
    RecipeMatchRequest,
    RecipeMatchResponse,
    RecipeSummaryResponse,
    SemanticSearchResponse,
    VectorSyncResponse,
)
from app.schemas.user import PaginatedHistoryResponse
from app.services.assistant_service import AssistantService
from app.services.matching_service import RecipeMatchingEngine
from app.services.recipe_service import RecipeService

router = APIRouter(
    prefix="/recipes",
    tags=["Recipes"],
    dependencies=[Depends(rate_limit_api)],
)


@router.get(
    "",
    response_model=PaginatedHistoryResponse[RecipeSummaryResponse],
    summary="List and filter starter recipes",
)
def list_recipes(
    db: Annotated[Session, Depends(get_db)],
    dietary: Annotated[list[str] | None, Query()] = None,
    category: str | None = None,
    cuisine: str | None = None,
    max_total_time: Annotated[int | None, Query(ge=1, le=600)] = None,
    q: str | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 24,
) -> PaginatedHistoryResponse[RecipeSummaryResponse]:
    """Browse recipes filtered by dietary tags, category, cuisine, cooking time, or text."""
    return RecipeService(db).list_recipes(
        dietary_filters=dietary,
        category=category,
        cuisine=cuisine,
        max_total_time=max_total_time,
        search_query=q,
        offset=offset,
        limit=limit,
    )


@router.get(
    "/search",
    response_model=SemanticSearchResponse,
    summary="Semantic recipe search via all-MiniLM-L6-v2 and ChromaDB",
)
async def semantic_search_recipes(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    q: Annotated[str, Query(min_length=1, max_length=200)],
    dietary: Annotated[list[str] | None, Query()] = None,
    category: str | None = None,
    cuisine: str | None = None,
    ingredient: Annotated[list[str] | None, Query()] = None,
    top_k: Annotated[int, Query(ge=1, le=50)] = 12,
) -> SemanticSearchResponse:
    """Rank recipes semantically using Sentence Transformers cosine similarity."""
    return await RecipeService(db).semantic_search(
        ai_registry=request.app.state.ai_registry,
        query=q,
        dietary_filters=dietary,
        category=category,
        cuisine=cuisine,
        ingredients=ingredient,
        top_k=top_k,
    )


@router.post(
    "/sync-embeddings",
    response_model=VectorSyncResponse,
    summary="Initialize or incrementally update ChromaDB recipe embeddings",
)
async def sync_recipe_embeddings(
    request: Request,
    _current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    force: bool = False,
) -> VectorSyncResponse:
    """Upsert missing or changed recipe embeddings into ChromaDB."""
    return await RecipeService(db).sync_vector_index(
        ai_registry=request.app.state.ai_registry,
        force=force,
    )


@router.post(
    "/match",
    response_model=RecipeMatchListResponse,
    summary="Match recipes against confirmed fridge scan and pantry ingredients",
)
def match_recipes(
    payload: RecipeMatchRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> RecipeMatchListResponse:
    """Classify recipes into CAN_MAKE_NOW, ALTERNATIVE_RECIPE, or ALMOST_READY."""
    return RecipeService(db).match_recipes(user=current_user, payload=payload)


@router.get(
    "/{recipe_id}",
    response_model=RecipeDetailResponse,
    summary="Get complete recipe details",
)
def get_recipe_detail(
    recipe_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> RecipeDetailResponse:
    """Fetch complete ingredients, steps, dietary tags, and nutrition status."""
    return RecipeService(db).get_recipe_detail(recipe_id)


@router.get(
    "/{recipe_id}/similar",
    response_model=SemanticSearchResponse,
    summary="Retrieve semantically similar recipes from ChromaDB",
)
async def get_similar_recipes(
    recipe_id: str,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    top_k: Annotated[int, Query(ge=1, le=20)] = 6,
) -> SemanticSearchResponse:
    """Find recipes with highest embedding similarity to `recipe_id`."""
    return await RecipeService(db).find_similar_recipes(
        ai_registry=request.app.state.ai_registry,
        recipe_id=recipe_id,
        top_k=top_k,
    )


@router.get(
    "/{recipe_id}/match",
    response_model=RecipeMatchResponse,
    summary="Check match status of a single recipe for the authenticated user",
)
def match_single_recipe(
    recipe_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    scan_id: int | None = None,
    include_pantry: bool = True,
) -> RecipeMatchResponse:
    """Evaluate missing ingredients and substitutions for one recipe against user inventory."""
    svc = RecipeService(db)
    recipe = svc.recipes.get_by_id(recipe_id)
    if recipe is None:
        raise NotFoundError(f"Recipe '{recipe_id}' not found.")
    available = set(
        svc.resolve_reliable_ingredients(
            user=current_user,
            scan_id=scan_id,
            include_pantry=include_pantry,
        )
    )
    rating_agg = svc.recipes.get_rating_aggregates().get(recipe.id)
    return RecipeMatchingEngine.evaluate_recipe(
        recipe,
        available_ingredients=available,
        rating_agg=rating_agg,
    ).match


@router.post(
    "/{recipe_id}/assist",
    response_model=RecipeAssistResponse,
    summary="Generate grounded Qwen2-1.5B cooking guidance, substitutions, or Q&A",
)
async def assist_with_recipe(
    recipe_id: str,
    payload: RecipeAssistRequest,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> RecipeAssistResponse:
    """Invoke local Qwen2-1.5B-Instruct (or honest fallback) grounded in recipe & inventory."""
    return await AssistantService(db, request.app.state.ai_registry).assist_for_recipe(
        user=current_user,
        recipe_id=recipe_id,
        payload=payload,
    )
