"""Orchestration service connecting recipe matching to local Qwen2 assistance."""

import logging

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.ai.llm_service import GroundedAssistantContext
from app.ai.registry import AIRegistry
from app.core.exceptions import NotFoundError
from app.models.user import User
from app.repositories.recipe_repository import RecipeRepository
from app.schemas.assistant import RecipeAssistRequest, RecipeAssistResponse
from app.services.matching_service import RecipeMatchingEngine
from app.services.recipe_service import RecipeService

logger = logging.getLogger(__name__)


class AssistantService:
    """Provides grounded Qwen2 recipe explanations, substitutions, and Q&A."""

    def __init__(self, session: Session, ai_registry: AIRegistry) -> None:
        self.session = session
        self.ai_registry = ai_registry
        self.recipes = RecipeRepository(session)
        self.recipe_service = RecipeService(session)

    async def assist_for_recipe(
        self,
        *,
        user: User,
        recipe_id: str,
        payload: RecipeAssistRequest,
    ) -> RecipeAssistResponse:
        """Assemble grounded recipe & inventory context and invoke local Qwen2 safely."""
        recipe = self.recipes.get_by_id(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")

        confirmed_list = self.recipe_service.resolve_reliable_ingredients(
            user=user,
            scan_id=payload.scan_id,
            include_pantry=payload.include_pantry,
        )
        rating_agg = self.recipes.get_rating_aggregates().get(recipe.id)
        evaluated = RecipeMatchingEngine.evaluate_recipe(
            recipe,
            available_ingredients=set(confirmed_list),
            rating_agg=rating_agg,
        )

        context = GroundedAssistantContext(
            recipe=recipe,
            match_info=evaluated.match,
            confirmed_ingredients=confirmed_list,
            user=user,
            mode=payload.mode,
            question=payload.question,
        )

        async with self.ai_registry.llm_semaphore:
            llm_res = await run_in_threadpool(
                self.ai_registry.llm.generate_guidance,
                context,
            )

        logger.info(
            "Assistant guidance recipe_id=%s mode=%s llm_available=%s generation_ms=%.2f",
            recipe.id,
            payload.mode,
            llm_res.llm_available,
            llm_res.generation_ms,
        )
        return RecipeAssistResponse(
            recipe_id=recipe.id,
            llm_available=llm_res.llm_available,
            model_name=llm_res.model_name,
            mode=payload.mode,
            summary=llm_res.summary,
            step_guidance=llm_res.step_guidance,
            substitution_advice=llm_res.substitution_advice,
            answer=llm_res.answer,
            grounding_warnings=llm_res.grounding_warnings,
            confirmed_ingredients_used=confirmed_list,
            missing_ingredients=evaluated.match.missing_ingredients,
            generation_ms=llm_res.generation_ms,
        )
