"""Repository and privacy helpers for anonymized detection correction feedback."""

import hashlib
import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.feedback import DetectionFeedback
from app.models.scan import FridgeScan
from app.repositories.base import BaseRepository


def build_anonymized_scan_hash(scan: FridgeScan) -> str:
    """Derive a one-way SHA-256 digest linking corrections per scene with zero PII."""
    created_token = scan.created_at.isoformat() if scan.created_at is not None else "unknown"
    material = f"fridge2recipe:anon:{scan.id}:{scan.image_width}x{scan.image_height}:{created_token}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def normalize_feedback_bbox(
    *,
    scan: FridgeScan,
    x_min: float | None,
    y_min: float | None,
    x_max: float | None,
    y_max: float | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Convert pixel bbox coordinates into clamped `[0.0, 1.0]` normalized ratios."""
    if None in (x_min, y_min, x_max, y_max) or scan.image_width <= 0 or scan.image_height <= 0:
        return None, None, None, None
    nx1 = max(0.0, min(1.0, float(x_min) / float(scan.image_width)))
    ny1 = max(0.0, min(1.0, float(y_min) / float(scan.image_height)))
    nx2 = max(0.0, min(1.0, float(x_max) / float(scan.image_width)))
    ny2 = max(0.0, min(1.0, float(y_max) / float(scan.image_height)))
    if nx2 <= nx1 or ny2 <= ny1:
        return None, None, None, None
    return round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)


class FeedbackRepository(BaseRepository[DetectionFeedback]):
    """Stores privacy-stripped correction events when telemetry capture is enabled."""

    _logger = logging.getLogger(__name__)

    def __init__(self, session: Session) -> None:
        super().__init__(session, DetectionFeedback)

    def record_correction(
        self,
        *,
        settings: Settings,
        scan: FridgeScan,
        feedback_action: str,
        original_label: str | None,
        corrected_label: str | None,
        confidence: float | None,
        detection_source: str,
        detection_model: str | None,
        bbox: tuple[float | None, float | None, float | None, float | None] | None,
        verification_status: str,
    ) -> DetectionFeedback | None:
        """Persist an anonymized feedback record unless disabled by privacy settings."""
        if not settings.ENABLE_CORRECTION_FEEDBACK:
            return None

        nx1, ny1, nx2, ny2 = (
            normalize_feedback_bbox(
                scan=scan,
                x_min=bbox[0],
                y_min=bbox[1],
                x_max=bbox[2],
                y_max=bbox[3],
            )
            if bbox is not None
            else (None, None, None, None)
        )
        safe_conf = (
            max(0.0, min(1.0, float(confidence))) if confidence is not None else None
        )
        row = DetectionFeedback(
            anonymized_scan_hash=build_anonymized_scan_hash(scan),
            feedback_action=feedback_action[:32],
            original_label=original_label[:120] if original_label else None,
            corrected_label=corrected_label[:120] if corrected_label else None,
            confidence=safe_conf,
            detection_source=detection_source[:24],
            detection_model=detection_model[:80] if detection_model else None,
            norm_x_min=nx1,
            norm_y_min=ny1,
            norm_x_max=nx2,
            norm_y_max=ny2,
            verification_status=verification_status[:32],
        )
        try:
            return self.add(row)
        except SQLAlchemyError as exc:
            self.session.rollback()
            self._logger.warning("Non-fatal feedback telemetry skip: %s", exc)
            return None

    def summarize_corrections(self) -> list[dict[str, Any]]:
        """Aggregate anonymized correction counts without exposing user or scan IDs."""
        stmt = (
            select(
                DetectionFeedback.feedback_action,
                DetectionFeedback.original_label,
                DetectionFeedback.corrected_label,
                func.count(DetectionFeedback.id).label("event_count"),
            )
            .group_by(
                DetectionFeedback.feedback_action,
                DetectionFeedback.original_label,
                DetectionFeedback.corrected_label,
            )
            .order_by(func.count(DetectionFeedback.id).desc())
        )
        rows = self.session.execute(stmt).all()
        return [
            {
                "feedback_action": r.feedback_action,
                "original_label": r.original_label,
                "corrected_label": r.corrected_label,
                "count": int(r.event_count),
            }
            for r in rows
        ]
