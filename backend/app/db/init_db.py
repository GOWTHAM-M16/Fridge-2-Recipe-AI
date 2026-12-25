"""Database migration runner using Alembic."""

from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import inspect

from alembic import command
from app.core.config import Settings
from app.db.session import create_sqlalchemy_engine

BACKEND_DIR = Path(__file__).resolve().parents[2]


def get_alembic_config(database_url: str | None = None) -> Config:
    """Build an Alembic Config bound to `backend/alembic.ini`."""
    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    if database_url:
        alembic_cfg.set_main_option("sqlalchemy.url", database_url)
    return alembic_cfg


def upgrade_database(revision: str = "head", database_url: str | None = None) -> None:
    """Apply Alembic migrations up to `revision`."""
    cfg = get_alembic_config(database_url)
    command.upgrade(cfg, revision)


def downgrade_database(revision: str = "base", database_url: str | None = None) -> None:
    """Revert Alembic migrations down to `revision`."""
    cfg = get_alembic_config(database_url)
    command.downgrade(cfg, revision)


def ensure_database_at_head(settings: Settings) -> bool:
    """Safely upgrade an initialized persistent DB if pending Alembic migrations exist."""
    db_url = settings.resolved_database_url
    if ":memory:" in db_url:
        return False

    cfg = get_alembic_config(db_url)
    target_heads = set(ScriptDirectory.from_config(cfg).get_heads())
    engine = create_sqlalchemy_engine(settings)
    try:
        with engine.connect() as conn:
            tables = set(inspect(conn).get_table_names())
            if "alembic_version" not in tables:
                return False
            current_heads = set(MigrationContext.configure(conn).get_current_heads())
    finally:
        engine.dispose()

    if current_heads != target_heads:
        command.upgrade(cfg, "head")
        return True
    return False
