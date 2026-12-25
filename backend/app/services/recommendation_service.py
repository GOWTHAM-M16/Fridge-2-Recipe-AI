"""Hybrid personalization engine combining ingredient match, taste similarity, and ratings."""

import logging

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.ai.registry import AIRegistry
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.models.interaction import RecipeRating
from app.models.recipe import Recipe
from app.models.user import User
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.recipe_repository import RecipeRepository
from app.schemas.recommendation import (
    RankedRecipeResponse,
    RateRecipeRequest,
    RecipeRatingResponse,
    RecommendationListResponse,
    RecommendationRequest,
)
from app.services.matching_service import RecipeMatchingEngine
from app.services.recipe_service import RecipeService, recipe_matches_filters

logger = logging.getLogger(__name__)

MIN_HISTORY_SIGNALS_FOR_PERSONALIZATION = 2


class RecommendationService:
    """Learns from ratings/history without fabricating personalization on cold start."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        ai_registry: AIRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.ai_registry = ai_registry
        self.recipes = RecipeRepository(session)
        self.interactions = InteractionRepository(session)
        self.recipe_service = RecipeService(session)

    def _to_rating_response(self, row: RecipeRating, recipe: Recipe) -> RecipeRatingResponse:
        return RecipeRatingResponse(
            id=row.id,
            user_id=row.user_id,
            recipe_id=row.recipe_id,
            recipe_name=recipe.name,
            recipe_cuisine=recipe.cuisine,
            recipe_category=recipe.category,
            rating=row.rating,
            review_text=row.review_text,
            is_favorite=row.is_favorite,
            is_disliked=row.is_disliked,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def rate_recipe(
        self,
        *,
        user: User,
        recipe_id: str,
        payload: RateRecipeRequest,
    ) -> RecipeRatingResponse:
        """Create or update user's 1-5 star rating, favorite, or dislike feedback."""
        recipe = self.recipes.get_by_id(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")

        row = self.interactions.get_user_rating(user.id, recipe_id)
        if row is None:
            row = RecipeRating(user_id=user.id, recipe_id=recipe_id)

        fields = payload.model_fields_set
        if "rating" in fields:
            row.rating = payload.rating
        if "review_text" in fields:
            row.review_text = payload.review_text.strip() if payload.review_text else None
        if "is_favorite" in fields and payload.is_favorite is not None:
            row.is_favorite = payload.is_favorite
            if payload.is_favorite:
                row.is_disliked = False
        if "is_disliked" in fields and payload.is_disliked is not None:
            row.is_disliked = payload.is_disliked
            if payload.is_disliked:
                row.is_favorite = False

        saved = self.interactions.save_rating(row)
        return self._to_rating_response(saved, recipe)

    def list_user_ratings_detailed(self, user: User) -> list[RecipeRatingResponse]:
        """List all ratings for `user` hydrated with recipe names and categories."""
        rows = self.interactions.list_all_user_ratings(user.id)
        return [self._to_rating_response(r, r.recipe) for r in rows if r.recipe is not None]

    def record_view(self, *, user: User, recipe_id: str) -> None:
        """Persist a recipe view interaction for personalization history."""
        recipe = self.recipes.get_by_id(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")
        self.interactions.add_activity(
            user_id=user.id,
            recipe_id=recipe_id,
            activity_type="viewed",
        )

    def _compute_profile_alignment(self, recipe: Recipe, user: User) -> float:
        """Score explicit profile fit (categories, dietary tags, prep time) in `[0.0, 1.0]`."""
        signals: list[float] = []

        if user.preferred_categories:
            pref_cats = {c.strip().lower() for c in user.preferred_categories}
            cat_match = (
                recipe.category.lower() in pref_cats or recipe.cuisine.lower() in pref_cats
            )
            signals.append(1.0 if cat_match else 0.25)

        if user.dietary_preferences:
            recipe_tags = {t.lower() for t in (recipe.dietary_tags or [])}
            user_tags = [t.lower() for t in user.dietary_preferences]
            hits = sum(1 for t in user_tags if t in recipe_tags)
            signals.append(hits / float(len(user_tags)))

        if user.preferred_prep_time_minutes is not None:
            if recipe.prep_time_minutes <= user.preferred_prep_time_minutes:
                signals.append(1.0)
            else:
                overage = recipe.prep_time_minutes - user.preferred_prep_time_minutes
                signals.append(max(0.1, 1.0 - (overage / 60.0)))

        if not signals:
            return 0.5
        return sum(signals) / float(len(signals))

    async def get_recommendations(
        self,
        *,
        user: User,
        payload: RecommendationRequest,
    ) -> RecommendationListResponse:
        """Rank candidate recipes via configurable hybrid weights and honest cold-start handling."""
        reliable_list = self.recipe_service.resolve_reliable_ingredients(
            user=user,
            scan_id=payload.scan_id,
            explicit_ingredients=payload.ingredients,
            include_pantry=payload.include_pantry,
        )
        available_set = set(reliable_list)

        all_recipes = self.recipes.list_all_ordered()
        rating_aggs = self.recipes.get_rating_aggregates()
        user_ratings = self.interactions.list_all_user_ratings(user.id)
        user_activities = self.interactions.list_user_activities(user.id, limit=150)

        rating_by_recipe = {r.recipe_id: r for r in user_ratings}
        cooked_ids = {
            a.recipe_id
            for a in user_activities
            if a.activity_type in ("cooked", "cook_along_completed")
        }

        # Positive signals used to construct learned taste vector and category affinity.
        positive_recipe_ids: list[str] = []
        liked_categories: dict[str, float] = {}
        disliked_categories: set[str] = set()

        for r in user_ratings:
            if r.is_disliked or (r.rating is not None and r.rating <= 2):
                if r.recipe:
                    disliked_categories.add(r.recipe.category.lower())
            elif r.is_favorite or (r.rating is not None and r.rating >= 4):
                positive_recipe_ids.append(r.recipe_id)
                if r.recipe:
                    weight = 1.0 if r.is_favorite or r.rating == 5 else 0.75
                    cat = r.recipe.category.lower()
                    liked_categories[cat] = max(liked_categories.get(cat, 0.0), weight)

        for cid in cooked_ids:
            if cid not in rating_by_recipe:
                positive_recipe_ids.append(cid)

        positive_recipe_ids = list(dict.fromkeys(positive_recipe_ids))
        history_signals_count = len(user_ratings) + len(cooked_ids)
        is_personalized = history_signals_count >= MIN_HISTORY_SIGNALS_FOR_PERSONALIZATION
        personalization_mode = "personalized" if is_personalized else "cold_start_fallback"

        candidates: list[tuple[Recipe, object]] = []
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

            evaluated = RecipeMatchingEngine.evaluate_recipe(
                recipe,
                available_ingredients=available_set,
                rating_agg=rating_aggs.get(recipe.id),
            )
            counts[evaluated.match.match_status] += 1
            if (
                payload.match_status_filter
                and evaluated.match.match_status != payload.match_status_filter
            ):
                continue
            candidates.append((recipe, evaluated))

        # Compute ChromaDB taste cosine similarity only when positive history exists.
        sim_scores: dict[str, float] = {}
        retrieval_ms = 0.0
        if is_personalized and positive_recipe_ids and candidates:
            candidate_ids = [r.id for r, _ in candidates]
            async with self.ai_registry.embedding_semaphore:
                await run_in_threadpool(
                    self.ai_registry.vector_store.sync_recipes,
                    all_recipes,
                )
                sim_scores, retrieval_ms = await run_in_threadpool(
                    self.ai_registry.vector_store.compute_preference_similarities,
                    positive_recipe_ids=positive_recipe_ids,
                    candidate_recipe_ids=candidate_ids,
                )

        w_ing = self.settings.RANK_WEIGHT_INGREDIENTS
        w_sim = self.settings.RANK_WEIGHT_SIMILARITY
        w_rat = self.settings.RANK_WEIGHT_RATING

        ranked: list[RankedRecipeResponse] = []
        for recipe, evaluated in candidates:
            ing_score = evaluated.coverage_ratio
            profile_fit = self._compute_profile_alignment(recipe, user)
            user_fb = rating_by_recipe.get(recipe.id)
            agg = rating_aggs.get(recipe.id)

            if is_personalized and recipe.id in sim_scores:
                similarity_score = 0.75 * sim_scores[recipe.id] + 0.25 * profile_fit
            else:
                similarity_score = profile_fit

            # Historical rating preference score
            if user_fb and user_fb.is_disliked:
                rating_score = 0.0
            elif user_fb and user_fb.rating is not None:
                rating_score = user_fb.rating / 5.0
            elif is_personalized and recipe.category.lower() in liked_categories:
                rating_score = 0.85 * liked_categories[recipe.category.lower()]
            elif is_personalized and recipe.category.lower() in disliked_categories:
                rating_score = 0.2
            elif agg is not None:
                rating_score = agg[0] / 5.0
            else:
                # Neutral baseline for unrated recipes during cold start
                rating_score = 0.5

            hybrid = (w_ing * ing_score) + (w_sim * similarity_score) + (w_rat * rating_score)
            # Push explicitly disliked recipes below non-disliked alternatives
            if user_fb and user_fb.is_disliked:
                hybrid *= 0.25

            if user_fb and user_fb.is_disliked:
                reason = "Marked as disliked in your feedback (ranked lower)."
            elif not is_personalized:
                reason = (
                    f"{evaluated.match.recommendation_reason} "
                    "Using ingredient-match & profile baseline (rate 2+ recipes to personalize)."
                )
            elif recipe.id in sim_scores and sim_scores[recipe.id] >= 0.65:
                reason = (
                    f"{evaluated.match.recommendation_reason} "
                    f"Matches your past favorites ({round(sim_scores[recipe.id] * 100)}% taste fit)."
                )
            else:
                reason = f"{evaluated.match.recommendation_reason} Ranked with your rating history."

            match_copy = evaluated.match.model_copy(update={"recommendation_reason": reason})
            ranked.append(
                RankedRecipeResponse(
                    match=match_copy,
                    hybrid_score=round(hybrid, 4),
                    ingredient_score=round(ing_score, 4),
                    similarity_score=round(similarity_score, 4),
                    rating_score=round(rating_score, 4),
                    user_rating=user_fb.rating if user_fb else None,
                    is_favorite=bool(user_fb.is_favorite) if user_fb else False,
                    is_disliked=bool(user_fb.is_disliked) if user_fb else False,
                    recommendation_reason=reason,
                )
            )

        has_inventory = len(available_set) > 0
        ranked.sort(
            key=lambda item: (
                item.is_disliked,
                has_inventory and item.ingredient_score <= 0.0,
                item.match.match_status != "CAN_MAKE_NOW",
                -item.hybrid_score,
                -item.ingredient_score,
                item.match.recipe.total_time_minutes,
            )
        )

        total = len(ranked)
        page = ranked[payload.offset : payload.offset + payload.limit]
        logger.info(
            "Generated recommendations user_id=%s mode=%s signals=%d retrieval_ms=%.2f total=%d",
            user.id,
            personalization_mode,
            history_signals_count,
            retrieval_ms,
            total,
        )
        return RecommendationListResponse(
            personalization_mode=personalization_mode,
            history_signals_count=history_signals_count,
            weights={
                "ingredients": w_ing,
                "similarity": w_sim,
                "rating": w_rat,
            },
            used_ingredients=reliable_list,
            retrieval_ms=retrieval_ms,
            total=total,
            offset=payload.offset,
            limit=payload.limit,
            counts_by_status=counts,
            items=page,
        )
