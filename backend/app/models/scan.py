"""Fridge scan, detected ingredient, and separate pantry staple ORM models."""

from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.user import User


class FridgeScan(Base, TimestampMixin):
    """Metadata for a single uploaded or camera-captured refrigerator scan."""

    __tablename__ = "fridge_scans"
    __table_args__ = (
        CheckConstraint("image_width > 0", name="positive_image_width"),
        CheckConstraint("image_height > 0", name="positive_image_height"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    image_format: Mapped[str] = mapped_column(String(16), nullable=False)
    preprocessing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    detection_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="processed", nullable=False)

    user: Mapped["User"] = relationship(back_populates="scans")
    ingredients: Mapped[list["DetectedIngredient"]] = relationship(
        back_populates="scan",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DetectedIngredient(Base, TimestampMixin):
    """Detected or manually added ingredient item tied to a refrigerator scan."""

    __tablename__ = "detected_ingredients"
    __table_args__ = (
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="valid_confidence_range",
        ),
        CheckConstraint(
            "(x_min IS NULL AND y_min IS NULL AND x_max IS NULL AND y_max IS NULL) OR "
            "(x_min IS NOT NULL AND y_min IS NOT NULL AND x_max IS NOT NULL AND y_max IS NOT NULL "
            "AND x_min >= 0 AND y_min >= 0 AND x_max > x_min AND y_max > y_min)",
            name="valid_bounding_box",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(
        ForeignKey("fridge_scans.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    raw_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    y_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    x_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    y_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(24), default="yolo", nullable=False)
    detection_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    is_confirmed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_rejected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    quantity: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(32), nullable=True)

    scan: Mapped["FridgeScan"] = relationship(back_populates="ingredients")

    @property
    def verification_status(self) -> str:
        """Compute explicit lifecycle status: Detected, Needs Verification, User Confirmed, or Rejected."""
        if self.is_rejected:
            return "Rejected"
        if self.is_confirmed:
            return "User Confirmed"
        if self.is_uncertain:
            return "Needs Verification"
        return "Detected"


class PantryItem(Base, TimestampMixin):
    """Pantry staple stored separately from visually detected refrigerator items."""

    __tablename__ = "pantry_items"
    __table_args__ = (UniqueConstraint("user_id", "name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    quantity: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    user: Mapped["User"] = relationship(back_populates="pantry_items")
