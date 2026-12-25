"""Privacy-safe correction feedback model for continual detector evaluation."""

from sqlalchemy import CheckConstraint, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class DetectionFeedback(Base, TimestampMixin):
    """Anonymized ingredient label/bbox correction stored without PII or raw filenames."""

    __tablename__ = "detection_feedback"
    __table_args__ = (
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="valid_feedback_confidence",
        ),
        CheckConstraint(
            "(norm_x_min IS NULL AND norm_y_min IS NULL AND norm_x_max IS NULL AND norm_y_max IS NULL) OR "
            "(norm_x_min >= 0.0 AND norm_y_min >= 0.0 AND norm_x_max <= 1.0 AND norm_y_max <= 1.0 "
            "AND norm_x_max > norm_x_min AND norm_y_max > norm_y_min)",
            name="valid_normalized_feedback_bbox",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    anonymized_scan_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    feedback_action: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    original_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    corrected_label: Mapped[str | None] = mapped_column(String(120), index=True, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    detection_source: Mapped[str] = mapped_column(String(24), default="yolo", nullable=False)
    detection_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    norm_x_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    norm_y_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    norm_x_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    norm_y_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)
