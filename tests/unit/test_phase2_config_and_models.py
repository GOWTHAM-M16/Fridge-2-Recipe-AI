"""Phase 2 unit tests: Settings validation, exception handlers, and SQLite ORM constraints."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import NotFoundError, register_exception_handlers
from app.db.base import Base
from app.db.session import create_session_factory, create_sqlalchemy_engine
from app.models import DetectedIngredient, FridgeScan, PantryItem, Recipe, RecipeRating, User


def test_settings_validates_ranking_weights_and_production_secret() -> None:
    """Verify ranking weights must sum to 1.0 and production requires a strong SECRET_KEY."""
    valid = Settings()
    assert abs(
        valid.RANK_WEIGHT_INGREDIENTS + valid.RANK_WEIGHT_SIMILARITY + valid.RANK_WEIGHT_RATING - 1.0
    ) < 1e-6

    with pytest.raises(ValidationError):
        Settings(
            RANK_WEIGHT_INGREDIENTS=0.6,
            RANK_WEIGHT_SIMILARITY=0.3,
            RANK_WEIGHT_RATING=0.3,
        )

    with pytest.raises(ValidationError):
        Settings(APP_ENV="production", SECRET_KEY="short")

    prod_settings = Settings(
        APP_ENV="production",
        SECRET_KEY="a" * 32,
    )
    assert prod_settings.APP_ENV == "production"


def test_settings_resolves_relative_sqlite_url_and_paths() -> None:
    """Verify relative SQLite paths resolve consistently against PROJECT_ROOT."""
    settings = Settings(DATABASE_URL="sqlite:///./data/test_custom.db")
    expected = (PROJECT_ROOT / "data" / "test_custom.db").resolve().as_posix()
    assert settings.resolved_database_url == f"sqlite:///{expected}"
    assert settings.is_sqlite is True
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024


def test_exception_handler_formats_domain_errors_safely() -> None:
    """Verify AppError subclasses render standardized JSON errors."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/missing")
    def missing_route() -> None:
        raise NotFoundError("Item was not found", details={"resource": "recipe"})

    with TestClient(app) as client:
        resp = client.get("/missing")

    assert resp.status_code == 404
    assert resp.json() == {
        "error": {
            "code": "not_found",
            "message": "Item was not found",
            "details": {"resource": "recipe"},
        }
    }


def _create_in_memory_session_factory():
    settings = Settings(DATABASE_URL="sqlite:///:memory:")
    engine = create_sqlalchemy_engine(settings)
    Base.metadata.create_all(bind=engine)
    return engine, create_session_factory(engine)


def test_sqlite_foreign_keys_pragma_and_cascade_delete() -> None:
    """Verify PRAGMA foreign_keys=ON is active and deletes cascade properly."""
    engine, session_factory = _create_in_memory_session_factory()
    try:
        with session_factory() as session:
            fk_enabled = session.execute(text("PRAGMA foreign_keys")).scalar_one()
            assert fk_enabled == 1

            user = User(
                email="chef@example.com",
                username="chef",
                hashed_password="hashed_value",
            )
            session.add(user)
            session.flush()

            scan = FridgeScan(
                user_id=user.id,
                image_filename="rand123.jpg",
                image_width=640,
                image_height=480,
                image_format="JPEG",
            )
            session.add(scan)
            session.flush()

            ingredient = DetectedIngredient(
                scan_id=scan.id,
                name="tomato",
                confidence=0.92,
                x_min=10.0,
                y_min=20.0,
                x_max=100.0,
                y_max=120.0,
            )
            pantry = PantryItem(user_id=user.id, name="salt")
            session.add_all([ingredient, pantry])
            session.commit()

            session.delete(user)
            session.commit()

            assert session.query(FridgeScan).count() == 0
            assert session.query(DetectedIngredient).count() == 0
            assert session.query(PantryItem).count() == 0
    finally:
        engine.dispose()


def test_sqlite_check_constraints_reject_invalid_bbox_confidence_and_rating(
    tmp_path: Path,
) -> None:
    """Verify database CheckConstraints enforce valid confidence, bbox, and rating bounds."""
    db_file = tmp_path / "constraints.db"
    settings = Settings(DATABASE_URL=f"sqlite:///{db_file.as_posix()}")
    engine = create_sqlalchemy_engine(settings)
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as session:
            user = User(email="u@example.com", username="user1", hashed_password="pw")
            recipe = Recipe(
                id="rec_1",
                name="Masala Omelette",
                description="Spiced egg omelette",
                category="Breakfast",
                cuisine="Indian",
                ingredients=[{"name": "egg", "quantity": 2, "unit": "pcs"}],
                prep_time_minutes=5,
                cook_time_minutes=5,
                difficulty="easy",
                instructions=["Beat eggs", "Cook on pan"],
                nutrition=None,
                dietary_tags=["vegetarian"],
            )
            scan = FridgeScan(
                user=user,
                image_filename="abc.png",
                image_width=800,
                image_height=600,
                image_format="PNG",
            )
            session.add_all([user, recipe, scan])
            session.commit()

            # Manual ingredient without bbox is allowed
            manual = DetectedIngredient(
                scan_id=scan.id,
                name="onion",
                confidence=1.0,
                source="manual",
            )
            session.add(manual)
            session.commit()

            # Invalid confidence (> 1.0) must fail
            bad_conf = DetectedIngredient(
                scan_id=scan.id,
                name="egg",
                confidence=1.5,
            )
            session.add(bad_conf)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            # Invalid bbox (x_max <= x_min) must fail
            bad_bbox = DetectedIngredient(
                scan_id=scan.id,
                name="egg",
                confidence=0.8,
                x_min=100.0,
                y_min=20.0,
                x_max=50.0,
                y_max=80.0,
            )
            session.add(bad_bbox)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            # Invalid rating (> 5) must fail
            bad_rating = RecipeRating(user_id=user.id, recipe_id=recipe.id, rating=6)
            session.add(bad_rating)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
    finally:
        engine.dispose()
