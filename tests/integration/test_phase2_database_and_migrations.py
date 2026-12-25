"""Phase 2 integration tests: Alembic migrations, BaseRepository CRUD, and DB health."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.core.config import Settings
from app.db.init_db import downgrade_database, upgrade_database
from app.db.session import create_session_factory, create_sqlalchemy_engine
from app.main import create_app
from app.models import User
from app.repositories.base import BaseRepository


def test_alembic_upgrade_and_downgrade_roundtrip(tmp_path: Path) -> None:
    """Verify Alembic migrations cleanly create and revert all Phase 2 tables."""
    db_path = tmp_path / "alembic_roundtrip.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    upgrade_database("head", database_url=db_url)

    engine = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    try:
        tables = set(inspect(engine).get_table_names())
        expected_tables = {
            "alembic_version",
            "users",
            "fridge_scans",
            "detected_ingredients",
            "pantry_items",
            "recipes",
            "recipe_ratings",
            "user_recipe_activities",
        }
        assert expected_tables.issubset(tables)
    finally:
        engine.dispose()

    downgrade_database("base", database_url=db_url)
    engine_after_down = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    try:
        tables_after = set(inspect(engine_after_down).get_table_names())
        assert "users" not in tables_after
        assert "recipes" not in tables_after
    finally:
        engine_after_down.dispose()

    upgrade_database("head", database_url=db_url)


def test_base_repository_crud_and_pagination(tmp_path: Path) -> None:
    """Verify BaseRepository performs typed CRUD and pagination against migrated SQLite."""
    db_path = tmp_path / "repo_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    engine = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            repo = BaseRepository(session, User)
            created_users = [
                repo.add(
                    User(
                        email=f"user{i}@example.com",
                        username=f"user{i}",
                        hashed_password="hashed_password",
                    )
                )
                for i in range(5)
            ]

            fetched = repo.get_by_id(created_users[0].id)
            assert fetched is not None
            assert fetched.username == "user0"

            page = repo.list_paginated(offset=1, limit=2)
            assert len(page) == 2
            assert [u.username for u in page] == ["user1", "user2"]

            repo.delete(fetched)
            assert repo.get_by_id(created_users[0].id) is None
    finally:
        engine.dispose()


def test_health_endpoint_reports_database_status(tmp_path: Path) -> None:
    """Verify `/api/v1/health` checks real SQLite connectivity and reports failures honestly."""
    db_path = tmp_path / "health_check.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(Settings(DATABASE_URL=db_url, PRELOAD_AI_MODELS=False))
    with TestClient(app) as client:
        ok_resp = client.get("/api/v1/health")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["status"] == "ok"
        assert ok_resp.json()["database"] == "connected"

        # Simulate a failing SQLAlchemy session factory to verify honest 503 reporting
        def failing_factory():
            from sqlalchemy.exc import OperationalError

            raise OperationalError("SELECT 1", {}, Exception("db down"))

        app.state.session_factory = failing_factory
        degraded_resp = client.get("/api/v1/health")
        assert degraded_resp.status_code == 503
        assert degraded_resp.json()["status"] == "degraded"
        assert degraded_resp.json()["database"] == "unavailable"
