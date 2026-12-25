"""User account and preference ORM model."""

from typing import TYPE_CHECKING

from sqlalchemy import JSON, Boolean, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.interaction import RecipeRating, UserRecipeActivity
    from app.models.scan import FridgeScan, PantryItem


class User(Base, TimestampMixin):
    """Registered user profile and stored dietary/personalization preferences."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    dietary_preferences: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    preferred_categories: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    preferred_prep_time_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    scans: Mapped[list["FridgeScan"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    pantry_items: Mapped[list["PantryItem"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    ratings: Mapped[list["RecipeRating"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    activities: Mapped[list["UserRecipeActivity"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
