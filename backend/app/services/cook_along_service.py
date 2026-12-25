"""Cook-Along Assistant session tracking, step timer extraction, and completion logic."""

import re

from sqlalchemy.orm import Session

from app.ai.registry import AIRegistry
from app.core.config import Settings
from app.core.exceptions import DomainValidationError, NotFoundError
from app.models.interaction import UserRecipeActivity
from app.models.recipe import Recipe
from app.models.user import User
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.recipe_repository import RecipeRepository
from app.schemas.cook_along import (
    CookAlongCompleteRequest,
    CookAlongProgressRequest,
    CookAlongSessionResponse,
    CookingHistoryItemResponse,
)
from app.schemas.recommendation import RateRecipeRequest
from app.services.recommendation_service import RecommendationService

TIMER_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:[-–]\s*(\d+(?:\.\d+)?)\s*)?(minutes?|mins?|min|seconds?|secs?|sec)\b",
    re.IGNORECASE,
)


def extract_step_timer_seconds(step_text: str) -> int | None:
    """Extract duration in seconds from cooking instruction text if explicitly mentioned."""
    match = TIMER_PATTERN.search(step_text)
    if not match:
        return None
    val_str = match.group(2) or match.group(1)
    unit = match.group(3).lower()
    amount = float(val_str)
    if unit.startswith("min"):
        return max(1, round(amount * 60))
    return max(1, round(amount))


class CookAlongService:
    """Manages interactive Cook-Along state, step validation, and post-cooking ratings."""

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

    def _get_recipe_or_raise(self, recipe_id: str) -> Recipe:
        recipe = self.recipes.get_by_id(recipe_id)
        if recipe is None:
            raise NotFoundError(f"Recipe '{recipe_id}' not found.")
        return recipe

    @staticmethod
    def _to_session_response(
        activity: UserRecipeActivity,
        recipe: Recipe,
    ) -> CookAlongSessionResponse:
        steps = list(recipe.instructions or [])
        timers = [extract_step_timer_seconds(s) for s in steps]
        return CookAlongSessionResponse(
            activity_id=activity.id,
            recipe_id=recipe.id,
            recipe_name=recipe.name,
            activity_type=activity.activity_type,
            current_step=activity.current_step or 0,
            total_steps=len(steps),
            completed_steps=list(activity.completed_steps or []),
            suggested_step_timers_seconds=timers,
            updated_at=activity.updated_at,
        )

    def start_or_resume(self, *, user: User, recipe_id: str) -> CookAlongSessionResponse:
        """Resume an active Cook-Along session or start a new one."""
        recipe = self._get_recipe_or_raise(recipe_id)
        latest = self.interactions.get_latest_cook_along(user_id=user.id, recipe_id=recipe.id)
        if latest is not None and latest.activity_type == "cook_along_started":
            return self._to_session_response(latest, recipe)

        created = self.interactions.add_activity(
            user_id=user.id,
            recipe_id=recipe.id,
            activity_type="cook_along_started",
            current_step=0,
            completed_steps=[],
        )
        return self._to_session_response(created, recipe)

    def update_progress(
        self,
        *,
        user: User,
        recipe_id: str,
        payload: CookAlongProgressRequest,
    ) -> CookAlongSessionResponse:
        """Persist current cooking step and completed step list."""
        recipe = self._get_recipe_or_raise(recipe_id)
        total_steps = len(recipe.instructions or [])
        if total_steps > 0 and payload.current_step >= total_steps:
            raise DomainValidationError(
                f"current_step ({payload.current_step}) must be less than total_steps ({total_steps})."
            )
        valid_completed = sorted(
            {idx for idx in payload.completed_steps if 0 <= idx < total_steps}
        )

        latest = self.interactions.get_latest_cook_along(user_id=user.id, recipe_id=recipe.id)
        if latest is None or latest.activity_type != "cook_along_started":
            latest = self.interactions.add_activity(
                user_id=user.id,
                recipe_id=recipe.id,
                activity_type="cook_along_started",
                current_step=payload.current_step,
                completed_steps=valid_completed,
            )
        else:
            latest.current_step = payload.current_step
            latest.completed_steps = valid_completed
            latest = self.interactions.save_activity(latest)
        return self._to_session_response(latest, recipe)

    def complete_session(
        self,
        *,
        user: User,
        recipe_id: str,
        payload: CookAlongCompleteRequest,
    ) -> CookAlongSessionResponse:
        """Mark recipe cooking complete and optionally save a 1-5 star rating."""
        recipe = self._get_recipe_or_raise(recipe_id)
        total_steps = len(recipe.instructions or [])
        all_done = list(range(total_steps))
        completed = (
            sorted({idx for idx in payload.completed_steps if 0 <= idx < total_steps})
            if payload.completed_steps is not None
            else all_done
        )

        latest = self.interactions.get_latest_cook_along(user_id=user.id, recipe_id=recipe.id)
        if latest is None or latest.activity_type != "cook_along_started":
            activity = self.interactions.add_activity(
                user_id=user.id,
                recipe_id=recipe.id,
                activity_type="cook_along_completed",
                current_step=max(0, total_steps - 1),
                completed_steps=completed,
            )
        else:
            latest.activity_type = "cook_along_completed"
            latest.current_step = max(0, total_steps - 1)
            latest.completed_steps = completed
            activity = self.interactions.save_activity(latest)

        if payload.rating is not None or payload.review_text:
            RecommendationService(self.session, self.settings, self.ai_registry).rate_recipe(
                user=user,
                recipe_id=recipe.id,
                payload=RateRecipeRequest(
                    rating=payload.rating,
                    review_text=payload.review_text,
                ),
            )
        return self._to_session_response(activity, recipe)

    def list_cooking_history(self, user: User) -> list[CookingHistoryItemResponse]:
        """Return user's recent cook-along & cooking history hydrated with recipe names."""
        activities = self.interactions.list_user_activities(user.id, limit=50)
        recipe_ids = list({a.recipe_id for a in activities})
        recipe_names: dict[str, str] = {}
        for rid in recipe_ids:
            r = self.recipes.get_by_id(rid)
            if r is not None:
                recipe_names[rid] = r.name

        return [
            CookingHistoryItemResponse(
                activity_id=a.id,
                recipe_id=a.recipe_id,
                recipe_name=recipe_names.get(a.recipe_id, a.recipe_id),
                activity_type=a.activity_type,
                current_step=a.current_step,
                completed_steps=list(a.completed_steps or []),
                updated_at=a.updated_at,
            )
            for a in activities
            if a.activity_type in ("cook_along_started", "cook_along_completed", "cooked")
        ]
