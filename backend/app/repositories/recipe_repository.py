"""Repository for recipe persistence, seeding, and rating aggregations."""

import json
import logging
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.interaction import RecipeRating
from app.models.recipe import Recipe
from app.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class RecipeRepository(BaseRepository[Recipe]):
    """Data-access operations for curated Recipe records and aggregate ratings."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Recipe)

    def seed_from_json(self, dataset_path: Path) -> int:
        """Idempotently seed recipes from JSON dataset; returns count of newly added recipes."""
        if not dataset_path.is_file():
            logger.warning("Recipe starter dataset not found at %s", dataset_path)
            return 0

        raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
        existing_ids = set(self.session.scalars(select(Recipe.id)).all())

        added = 0
        for item in raw_items:
            rid = str(item["id"])
            if rid in existing_ids:
                continue
            self.session.add(
                Recipe(
                    id=rid,
                    name=item["name"],
                    description=item["description"],
                    image_url=item.get("image_url"),
                    category=item["category"],
                    cuisine=item["cuisine"],
                    ingredients=item["ingredients"],
                    prep_time_minutes=int(item["prep_time_minutes"]),
                    cook_time_minutes=int(item["cook_time_minutes"]),
                    difficulty=item["difficulty"],
                    instructions=item["instructions"],
                    nutrition=item.get("nutrition"),
                    dietary_tags=item.get("dietary_tags", []),
                )
            )
            added += 1

        if added > 0:
            self.session.commit()
            logger.info("Seeded %d recipes from %s", added, dataset_path.name)
        return added

    def get_rating_aggregates(self) -> dict[str, tuple[float, int]]:
        """Return `{recipe_id: (avg_rating, count)}` for all rated recipes."""
        stmt = (
            select(
                RecipeRating.recipe_id,
                func.avg(RecipeRating.rating),
                func.count(RecipeRating.rating),
            )
            .where(RecipeRating.rating.is_not(None))
            .group_by(RecipeRating.recipe_id)
        )
        rows = self.session.execute(stmt).all()
        return {
            str(recipe_id): (round(float(avg_val), 2), int(cnt))
            for recipe_id, avg_val, cnt in rows
            if avg_val is not None and cnt > 0
        }

    def list_all_ordered(self) -> list[Recipe]:
        """Fetch all recipes deterministically by ID."""
        stmt = select(Recipe).order_by(Recipe.id.asc())
        return list(self.session.scalars(stmt).all())
