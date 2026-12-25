"""add_ingredient_verification_status

Revision ID: 7c2e9a4b1f10
Revises: 6646c797b240
Create Date: 2026-12-14 23:10:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "7c2e9a4b1f10"
down_revision: str | Sequence[str] | None = "6646c797b240"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add detection_model and is_rejected columns to detected_ingredients."""
    with op.batch_alter_table("detected_ingredients", schema=None) as batch_op:
        batch_op.add_column(sa.Column("detection_model", sa.String(length=80), nullable=True))
        batch_op.add_column(
            sa.Column(
                "is_rejected",
                sa.Boolean(),
                server_default=sa.text("0"),
                nullable=False,
            )
        )


def downgrade() -> None:
    """Drop detection_model and is_rejected columns from detected_ingredients."""
    with op.batch_alter_table("detected_ingredients", schema=None) as batch_op:
        batch_op.drop_column("is_rejected")
        batch_op.drop_column("detection_model")
