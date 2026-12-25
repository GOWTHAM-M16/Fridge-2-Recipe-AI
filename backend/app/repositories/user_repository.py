"""Repository for user accounts, preferences, and per-user history queries."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.interaction import RecipeRating, UserRecipeActivity
from app.models.recipe import Recipe
from app.models.scan import DetectedIngredient, FridgeScan
from app.models.user import User
from app.repositories.base import BaseRepository


class UserRepository(BaseRepository[User]):
    """Data-access operations for User and user-scoped history tables."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, User)

    def get_by_email(self, email: str) -> User | None:
        stmt = select(User).where(User.email == email.strip().lower())
        return self.session.scalars(stmt).first()

    def get_by_username(self, username: str) -> User | None:
        stmt = select(User).where(User.username == username.strip().lower())
        return self.session.scalars(stmt).first()

    def save_user(self, user: User) -> User:
        self.session.add(user)
        self.session.commit()
        self.session.refresh(user)
        return user

    def list_user_scans(
        self,
        user_id: int,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[FridgeScan], int]:
        total_stmt = select(func.count()).select_from(FridgeScan).where(
            FridgeScan.user_id == user_id
        )
        total = int(self.session.scalar(total_stmt) or 0)

        items_stmt = (
            select(FridgeScan)
            .where(FridgeScan.user_id == user_id)
            .order_by(FridgeScan.created_at.desc(), FridgeScan.id.desc())
            .offset(offset)
            .limit(limit)
        )
        items = list(self.session.scalars(items_stmt).all())
        return items, total

    def get_dashboard_counts(self, user_id: int) -> dict[str, int]:
        """Compute real dashboard statistics for a user directly from SQLite."""
        total_scans = int(
            self.session.scalar(
                select(func.count()).select_from(FridgeScan).where(FridgeScan.user_id == user_id)
            )
            or 0
        )
        detected_ingredients = int(
            self.session.scalar(
                select(func.count())
                .select_from(DetectedIngredient)
                .join(FridgeScan, DetectedIngredient.scan_id == FridgeScan.id)
                .where(
                    FridgeScan.user_id == user_id,
                    DetectedIngredient.is_rejected.is_(False),
                )
            )
            or 0
        )
        confirmed_ingredients = int(
            self.session.scalar(
                select(func.count())
                .select_from(DetectedIngredient)
                .join(FridgeScan, DetectedIngredient.scan_id == FridgeScan.id)
                .where(
                    FridgeScan.user_id == user_id,
                    DetectedIngredient.is_confirmed.is_(True),
                    DetectedIngredient.is_rejected.is_(False),
                )
            )
            or 0
        )
        available_recipes = int(
            self.session.scalar(select(func.count()).select_from(Recipe)) or 0
        )
        recently_cooked_recipes = int(
            self.session.scalar(
                select(func.count())
                .select_from(UserRecipeActivity)
                .where(
                    UserRecipeActivity.user_id == user_id,
                    UserRecipeActivity.activity_type.in_(["cooked", "cook_along_completed"]),
                )
            )
            or 0
        )
        favorite_recipes = int(
            self.session.scalar(
                select(func.count())
                .select_from(RecipeRating)
                .where(
                    RecipeRating.user_id == user_id,
                    RecipeRating.is_favorite.is_(True),
                )
            )
            or 0
        )
        return {
            "total_scans": total_scans,
            "detected_ingredients": detected_ingredients,
            "confirmed_ingredients": confirmed_ingredients,
            "available_recipes": available_recipes,
            "recently_cooked_recipes": recently_cooked_recipes,
            "favorite_recipes": favorite_recipes,
        }

    def get_scan_by_id(self, scan_id: int) -> FridgeScan | None:
        return self.session.get(FridgeScan, scan_id)

    def list_user_ratings(
        self,
        user_id: int,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[RecipeRating], int]:
        total_stmt = select(func.count()).select_from(RecipeRating).where(
            RecipeRating.user_id == user_id
        )
        total = int(self.session.scalar(total_stmt) or 0)

        items_stmt = (
            select(RecipeRating)
            .where(RecipeRating.user_id == user_id)
            .order_by(RecipeRating.updated_at.desc(), RecipeRating.id.desc())
            .offset(offset)
            .limit(limit)
        )
        items = list(self.session.scalars(items_stmt).all())
        return items, total
