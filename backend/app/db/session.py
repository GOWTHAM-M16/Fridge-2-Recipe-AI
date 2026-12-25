"""SQLAlchemy engine creation, SQLite PRAGMA configuration, and session utilities."""

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings

logger = logging.getLogger(__name__)


def _ensure_sqlite_parent_dir(database_url: str) -> bool:
    """Create parent folder for file-backed SQLite DBs; return True if in-memory."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return False

    raw_path = database_url[len(prefix) :]
    if raw_path == ":memory:" or raw_path.startswith("file::memory:"):
        return True

    db_file = Path(raw_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return False


def create_sqlalchemy_engine(settings: Settings) -> Engine:
    """Build a configured SQLAlchemy Engine for the given Settings."""
    database_url = settings.resolved_database_url
    engine_kwargs: dict[str, Any] = {
        "echo": settings.SQLALCHEMY_ECHO,
        "future": True,
    }

    is_memory_sqlite = False
    if settings.is_sqlite:
        is_memory_sqlite = _ensure_sqlite_parent_dir(database_url)
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        if is_memory_sqlite:
            engine_kwargs["poolclass"] = StaticPool

    engine = create_engine(database_url, **engine_kwargs)

    if settings.is_sqlite:

        @event.listens_for(engine, "connect")
        def _configure_sqlite_connection(dbapi_connection: Any, _: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=10000")
            if not is_memory_sqlite:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def check_database_connection(session_factory: sessionmaker[Session]) -> bool:
    """Verify database connectivity by executing `SELECT 1`."""
    try:
        with session_factory() as session:
            session.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.error("Database connectivity check failed: %s", exc)
        return False
