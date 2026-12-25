"""Recipe catalog ORM model."""

from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, CheckConstraint, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.interaction import RecipeRating, UserRecipeActivity


class Recipe(Base, TimestampMixin):
    """Structured recipe record backed by curated dataset entries."""

    __tablename__ = "recipes"
    __table_args__ = (
        CheckConstraint("prep_time_minutes >= 0", name="non_negative_prep_time"),
        CheckConstraint("cook_time_minutes >= 0", name="non_negative_cook_time"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    image_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    category: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    cuisine: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    ingredients: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    prep_time_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    cook_time_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    difficulty: Mapped[str] = mapped_column(String(32), nullable=False)
    instructions: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    nutrition: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    dietary_tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)

    ratings: Mapped[list["RecipeRating"]] = relationship(
        back_populates="recipe",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    activities: Mapped[list["UserRecipeActivity"]] = relationship(
        back_populates="recipe",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
