"""Recipe catalog, dietary filtering, and inventory-grounded matching service."""

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.ai.registry import AIRegistry
from app.core.exceptions import NotFoundError
from app.models.recipe import Recipe
from app.models.user import User
from app.repositories.recipe_repository import RecipeRepository
from app.schemas.recipe import (
    RecipeDetailResponse,
    RecipeIngredientSchema,
    RecipeMatchListResponse,
    RecipeMatchRequest,
    RecipeSummaryResponse,
    SemanticRecipeHitResponse,
    SemanticSearchResponse,
    VectorSyncResponse,
)
from app.schemas.user import PaginatedHistoryResponse
from app.services.inventory_service import InventoryService
from app.services.matching_service import (
    RecipeMatchingEngine,
    build_recipe_summary,
    normalize_ingredient_name,
)

MATCH_STATUS_PRIORITY = {
    "CAN_MAKE_NOW": 0,
    "ALTERNATIVE_RECIPE": 1,
    "ALMOST_READY": 2,
}


def recipe_matches_filters(
    recipe: Recipe,
    *,
    dietary_filters: list[str] | None = None,
    category: str | None = None,
    cuisine: str | None = None,
    max_total_time: int | None = None,
    search_query: str | None = None,
) -> bool:
    """Apply exact dietary, category, cuisine, time, and text filters."""
    if dietary_filters:
        recipe_tags = {t.lower() for t in (recipe.dietary_tags or [])}
        if not all(tag.lower() in recipe_tags for tag in dietary_filters):
            return False
    if category and recipe.category.lower() != category.strip().lower():
        return False
    if cuisine and recipe.cuisine.lower() != cuisine.strip().lower():
        return False
    if (
        max_total_time is not None
        and (recipe.prep_time_minutes + recipe.cook_time_minutes) > max_total_time
    ):
        return False
    if search_query:
        q = search_query.strip().lower()
        haystack = " ".join(
            [
                recipe.name,
                recipe.description,
                recipe.category,
                recipe.cuisine,
                *(str(i.get("name", "")) for i in (recipe.ingredients or [])),
            ]
        ).lower()
        if q not in haystack:
            return False
    return True


class RecipeService:
    """Coordinates recipe catalog queries and confirmed-inventory matching."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.recipes = RecipeRepository(session)
        self.inventory = InventoryService(session)

    def list_recipes(
        self,
        *,
        dietary_filters: list[str] | None = None,
        category: str | None = None,
        cuisine: str | None = None,
        max_total_time: int | None = None,
        search_query: str | None = None,
        offset: int = 0,
        limit: int = 24,
    ) -> PaginatedHistoryResponse[RecipeSummaryResponse]:
        """List filtered recipes with aggregate ratings and honest nutrition markers."""
        all_recipes = self.recipes.list_all_ordered()
        rating_aggs = self.recipes.get_rating_aggregates()

        filtered = [
            r
            for r in all_recipes
            if recipe_matches_filters(
                r,
                dietary_filters=dietary_filters,
                category=category,
                cuisine=cuisine,
                max_total_time=max_total_time,
                search_query=search_query,
            )
        ]
        total = len(filtered)
        page = filtered[offset : offset + limit]
        return PaginatedHistoryResponse[RecipeSummaryResponse](
            items=[build_recipe_summary(r, rating_agg=rating_aggs.get(r.id)) for r in page],
            total=total,
            offset=offset,
            limit=limit,
        )

    def get_recipe_detail(self, recipe_id: str) -> RecipeDetailResponse:
        """Return complete recipe details including ingredients and step instructions."""
        recipe = self.recipes.get_by_id(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")
        rating_agg = self.recipes.get_rating_aggregates().get(recipe.id)
        summary = build_recipe_summary(recipe, rating_agg=rating_agg)
        return RecipeDetailResponse(
            **summary.model_dump(),
            ingredients=[RecipeIngredientSchema(**item) for item in recipe.ingredients],
            instructions=list(recipe.instructions),
        )

    def resolve_reliable_ingredients(
        self,
        *,
        user: User,
        scan_id: int | None = None,
        explicit_ingredients: list[str] | None = None,
        include_pantry: bool = True,
    ) -> list[str]:
        """Collect normalized confirmed available ingredients from scan and/or pantry."""
        names: list[str] = []
        if scan_id is not None:
            inv = self.inventory.get_scan_inventory(
                user=user,
                scan_id=scan_id,
                include_pantry=include_pantry,
            )
            names.extend(inv.reliable_ingredient_names)
        elif include_pantry:
            for p in self.inventory.list_pantry_items(user):
                if p.is_available:
                    names.append(p.name)

        if explicit_ingredients:
            names.extend(explicit_ingredients)

        normalized: list[str] = []
        seen: set[str] = set()
        for raw in names:
            norm = normalize_ingredient_name(raw)
            if norm and norm not in seen:
                seen.add(norm)
                normalized.append(norm)
        return normalized

    def match_recipes(
        self,
        *,
        user: User,
        payload: RecipeMatchRequest,
    ) -> RecipeMatchListResponse:
        """Match recipes strictly against confirmed available ingredients."""
        reliable_list = self.resolve_reliable_ingredients(
            user=user,
            scan_id=payload.scan_id,
            explicit_ingredients=payload.ingredients,
            include_pantry=payload.include_pantry,
        )
        available_set = set(reliable_list)

        all_recipes = self.recipes.list_all_ordered()
        rating_aggs = self.recipes.get_rating_aggregates()

        evaluated = []
        counts = {"CAN_MAKE_NOW": 0, "ALTERNATIVE_RECIPE": 0, "ALMOST_READY": 0}

        for recipe in all_recipes:
            if not recipe_matches_filters(
                recipe,
                dietary_filters=payload.dietary_filters,
                category=payload.category,
                cuisine=payload.cuisine,
                max_total_time=payload.max_total_time,
            ):
                continue

            result = RecipeMatchingEngine.evaluate_recipe(
                recipe,
                available_ingredients=available_set,
                rating_agg=rating_aggs.get(recipe.id),
            )
            counts[result.match.match_status] += 1
            if (
                payload.match_status_filter
                and result.match.match_status != payload.match_status_filter
            ):
                continue
            evaluated.append(result)

        evaluated.sort(
            key=lambda item: (
                MATCH_STATUS_PRIORITY[item.match.match_status],
                -item.coverage_ratio,
                item.match.recipe.total_time_minutes,
                item.match.recipe.name,
            )
        )

        total = len(evaluated)
        page = [item.match for item in evaluated[payload.offset : payload.offset + payload.limit]]
        return RecipeMatchListResponse(
            used_ingredients=reliable_list,
            total=total,
            offset=payload.offset,
            limit=payload.limit,
            counts_by_status=counts,
            items=page,
        )

    async def sync_vector_index(
        self,
        *,
        ai_registry: AIRegistry,
        force: bool = False,
    ) -> VectorSyncResponse:
        """Initialize or incrementally update ChromaDB embeddings from SQLite recipes."""
        all_recipes = self.recipes.list_all_ordered()
        async with ai_registry.embedding_semaphore:
            stats = await run_in_threadpool(
                ai_registry.vector_store.sync_recipes,
                all_recipes,
                force=force,
            )
        return VectorSyncResponse(**stats)

    async def semantic_search(
        self,
        *,
        ai_registry: AIRegistry,
        query: str,
        dietary_filters: list[str] | None = None,
        category: str | None = None,
        cuisine: str | None = None,
        ingredients: list[str] | None = None,
        top_k: int = 12,
    ) -> SemanticSearchResponse:
        """Semantic search over ChromaDB embeddings with optional dietary/ingredient filters."""
        all_recipes = self.recipes.list_all_ordered()
        recipe_map = {r.id: r for r in all_recipes}
        rating_aggs = self.recipes.get_rating_aggregates()

        async with ai_registry.embedding_semaphore:
            # Ensure index exists if app started with PRELOAD_AI_MODELS=False
            await run_in_threadpool(ai_registry.vector_store.sync_recipes, all_recipes)
            vec_res = await run_in_threadpool(
                ai_registry.vector_store.semantic_search,
                query,
                top_k=max(top_k * 3, 30),
                category=category,
                cuisine=cuisine,
            )

        required_ingredients = {
            normalize_ingredient_name(item)
            for item in (ingredients or [])
            if normalize_ingredient_name(item)
        }
        hits: list[SemanticRecipeHitResponse] = []
        for hit in vec_res.hits:
            recipe = recipe_map.get(hit.recipe_id)
            if recipe is None:
                continue
            if not recipe_matches_filters(
                recipe,
                dietary_filters=dietary_filters,
                category=category,
                cuisine=cuisine,
            ):
                continue
            if required_ingredients:
                recipe_ing_names = {
                    normalize_ingredient_name(str(i.get("name", "")))
                    for i in (recipe.ingredients or [])
                }
                if not required_ingredients.issubset(recipe_ing_names):
                    continue
            hits.append(
                SemanticRecipeHitResponse(
                    recipe=build_recipe_summary(recipe, rating_agg=rating_aggs.get(recipe.id)),
                    similarity_score=hit.similarity,
                )
            )
            if len(hits) >= top_k:
                break

        return SemanticSearchResponse(
            query=query,
            retrieval_ms=vec_res.retrieval_ms,
            items=hits,
        )

    async def find_similar_recipes(
        self,
        *,
        ai_registry: AIRegistry,
        recipe_id: str,
        top_k: int = 6,
    ) -> SemanticSearchResponse:
        """Find semantically similar recipes for `recipe_id` using stored Chroma embeddings."""
        anchor = self.recipes.get_by_id(recipe_id)
        if anchor is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")

        all_recipes = self.recipes.list_all_ordered()
        recipe_map = {r.id: r for r in all_recipes}
        rating_aggs = self.recipes.get_rating_aggregates()

        async with ai_registry.embedding_semaphore:
            await run_in_threadpool(ai_registry.vector_store.sync_recipes, all_recipes)
            vec_res = await run_in_threadpool(
                ai_registry.vector_store.find_similar_recipes,
                recipe_id,
                top_k=top_k,
            )

        hits = [
            SemanticRecipeHitResponse(
                recipe=build_recipe_summary(
                    recipe_map[hit.recipe_id],
                    rating_agg=rating_aggs.get(hit.recipe_id),
                ),
                similarity_score=hit.similarity,
            )
            for hit in vec_res.hits
            if hit.recipe_id in recipe_map
        ]
        return SemanticSearchResponse(
            query=f"similar:{recipe_id}",
            retrieval_ms=vec_res.retrieval_ms,
            items=hits,
        )
