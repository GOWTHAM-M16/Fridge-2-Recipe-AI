"""Repository for per-user recipe ratings, favorites, dislikes, and cooking history."""

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.interaction import RecipeRating, UserRecipeActivity
from app.repositories.base import BaseRepository


class InteractionRepository(BaseRepository[RecipeRating]):
    """Data-access operations for user feedback and activity logs."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, RecipeRating)

    def get_user_rating(self, user_id: int, recipe_id: str) -> RecipeRating | None:
        stmt = select(RecipeRating).where(
            RecipeRating.user_id == user_id,
            RecipeRating.recipe_id == recipe_id,
        )
        return self.session.scalars(stmt).first()

    def list_all_user_ratings(self, user_id: int) -> list[RecipeRating]:
        stmt = (
            select(RecipeRating)
            .options(selectinload(RecipeRating.recipe))
            .where(RecipeRating.user_id == user_id)
            .order_by(RecipeRating.updated_at.desc(), RecipeRating.id.desc())
        )
        return list(self.session.scalars(stmt).all())

    def save_rating(self, rating_row: RecipeRating) -> RecipeRating:
        self.session.add(rating_row)
        self.session.commit()
        self.session.refresh(rating_row)
        return rating_row

    def add_activity(
        self,
        *,
        user_id: int,
        recipe_id: str,
        activity_type: str,
        current_step: int | None = None,
        completed_steps: list[int] | None = None,
    ) -> UserRecipeActivity:
        activity = UserRecipeActivity(
            user_id=user_id,
            recipe_id=recipe_id,
            activity_type=activity_type,
            current_step=current_step,
            completed_steps=completed_steps or [],
        )
        self.session.add(activity)
        self.session.commit()
        self.session.refresh(activity)
        return activity

    def save_activity(self, activity: UserRecipeActivity) -> UserRecipeActivity:
        self.session.add(activity)
        self.session.commit()
        self.session.refresh(activity)
        return activity

    def list_user_activities(
        self,
        user_id: int,
        *,
        limit: int = 100,
    ) -> list[UserRecipeActivity]:
        stmt = (
            select(UserRecipeActivity)
            .where(UserRecipeActivity.user_id == user_id)
            .order_by(UserRecipeActivity.updated_at.desc(), UserRecipeActivity.id.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_latest_cook_along(
        self,
        *,
        user_id: int,
        recipe_id: str,
    ) -> UserRecipeActivity | None:
        stmt = (
            select(UserRecipeActivity)
            .where(
                UserRecipeActivity.user_id == user_id,
                UserRecipeActivity.recipe_id == recipe_id,
                UserRecipeActivity.activity_type.in_(
                    ["cook_along_started", "cook_along_completed"]
                ),
            )
            .order_by(UserRecipeActivity.updated_at.desc(), UserRecipeActivity.id.desc())
        )
        return self.session.scalars(stmt).first()
