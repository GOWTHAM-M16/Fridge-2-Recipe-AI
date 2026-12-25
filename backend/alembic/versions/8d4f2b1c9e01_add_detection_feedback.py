"""add_detection_feedback

Revision ID: 8d4f2b1c9e01
Revises: 7c2e9a4b1f10
Create Date: 2026-12-15 16:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "8d4f2b1c9e01"
down_revision: str | Sequence[str] | None = "7c2e9a4b1f10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create anonymized detection_feedback table without storing PII."""
    op.create_table(
        "detection_feedback",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("anonymized_scan_hash", sa.String(length=64), nullable=False),
        sa.Column("feedback_action", sa.String(length=32), nullable=False),
        sa.Column("original_label", sa.String(length=120), nullable=True),
        sa.Column("corrected_label", sa.String(length=120), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("detection_source", sa.String(length=24), nullable=False),
        sa.Column("detection_model", sa.String(length=80), nullable=True),
        sa.Column("norm_x_min", sa.Float(), nullable=True),
        sa.Column("norm_y_min", sa.Float(), nullable=True),
        sa.Column("norm_x_max", sa.Float(), nullable=True),
        sa.Column("norm_y_max", sa.Float(), nullable=True),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name=op.f("ck_detection_feedback_valid_feedback_confidence"),
        ),
        sa.CheckConstraint(
            "(norm_x_min IS NULL AND norm_y_min IS NULL AND norm_x_max IS NULL AND norm_y_max IS NULL) OR "
            "(norm_x_min >= 0.0 AND norm_y_min >= 0.0 AND norm_x_max <= 1.0 AND norm_y_max <= 1.0 "
            "AND norm_x_max > norm_x_min AND norm_y_max > norm_y_min)",
            name=op.f("ck_detection_feedback_valid_normalized_feedback_bbox"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_detection_feedback")),
    )
    with op.batch_alter_table("detection_feedback", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_detection_feedback_anonymized_scan_hash"),
            ["anonymized_scan_hash"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detection_feedback_corrected_label"),
            ["corrected_label"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detection_feedback_feedback_action"),
            ["feedback_action"],
            unique=False,
        )


def downgrade() -> None:
    """Drop anonymized detection_feedback table."""
    with op.batch_alter_table("detection_feedback", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_detection_feedback_feedback_action"))
        batch_op.drop_index(batch_op.f("ix_detection_feedback_corrected_label"))
        batch_op.drop_index(batch_op.f("ix_detection_feedback_anonymized_scan_hash"))

    op.drop_table("detection_feedback")
