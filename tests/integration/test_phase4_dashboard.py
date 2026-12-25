"""Phase 4 integration tests: per-user dashboard statistics and isolation."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app
from app.models import DetectedIngredient, FridgeScan, Recipe, RecipeRating, UserRecipeActivity


def test_dashboard_summary_counts_only_authenticated_users_data(tmp_path: Path) -> None:
    """Verify `/users/me/dashboard` computes real SQLite counts scoped to the caller."""
    db_path = tmp_path / "dash.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)
    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            RECIPE_DATASET_PATH=tmp_path / "no_seed.json",
            SECRET_KEY="dashboard-test-secret-key-32-chars-min",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        assert client.get("/api/v1/users/me/dashboard").status_code == 401

        alice = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice_dash@example.com",
                "username": "alice_dash",
                "password": "Password123",
            },
        ).json()
        bob = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob_dash@example.com",
                "username": "bob_dash",
                "password": "Password123",
            },
        ).json()

        alice_headers = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}
        empty_dash = client.get("/api/v1/users/me/dashboard", headers=alice_headers)
        assert empty_dash.status_code == 200
        assert empty_dash.json()["stats"] == {
            "total_scans": 0,
            "detected_ingredients": 0,
            "confirmed_ingredients": 0,
            "available_recipes": 0,
            "recently_cooked_recipes": 0,
            "favorite_recipes": 0,
        }
        assert empty_dash.json()["recent_scans"] == []

        with app.state.session_factory() as session:
            recipe = Recipe(
                id="dash_rec_1",
                name="Tomato Soup",
                description="Fresh tomato soup",
                category="Soup",
                cuisine="International",
                ingredients=[{"name": "tomato", "quantity": 4, "unit": "pcs"}],
                prep_time_minutes=10,
                cook_time_minutes=15,
                difficulty="easy",
                instructions=["Simmer tomatoes", "Blend smooth"],
                nutrition=None,
                dietary_tags=["vegetarian", "vegan"],
            )
            session.add(recipe)
            session.flush()

            alice_scan = FridgeScan(
                user_id=alice["user"]["id"],
                image_filename="alice.jpg",
                image_width=640,
                image_height=480,
                image_format="JPEG",
            )
            bob_scan = FridgeScan(
                user_id=bob["user"]["id"],
                image_filename="bob.jpg",
                image_width=640,
                image_height=480,
                image_format="JPEG",
            )
            session.add_all([alice_scan, bob_scan])
            session.flush()

            session.add_all(
                [
                    DetectedIngredient(
                        scan_id=alice_scan.id,
                        name="tomato",
                        confidence=0.91,
                        is_confirmed=True,
                    ),
                    DetectedIngredient(
                        scan_id=alice_scan.id,
                        name="onion",
                        confidence=0.72,
                        is_confirmed=False,
                    ),
                    DetectedIngredient(
                        scan_id=bob_scan.id,
                        name="carrot",
                        confidence=0.88,
                        is_confirmed=True,
                    ),
                    RecipeRating(
                        user_id=alice["user"]["id"],
                        recipe_id=recipe.id,
                        rating=5,
                        is_favorite=True,
                    ),
                    RecipeRating(
                        user_id=bob["user"]["id"],
                        recipe_id=recipe.id,
                        rating=4,
                        is_favorite=True,
                    ),
                    UserRecipeActivity(
                        user_id=alice["user"]["id"],
                        recipe_id=recipe.id,
                        activity_type="cook_along_completed",
                        current_step=2,
                        completed_steps=[0, 1],
                    ),
                ]
            )
            session.commit()

        populated = client.get("/api/v1/users/me/dashboard", headers=alice_headers)
        assert populated.status_code == 200
        body = populated.json()
        assert body["stats"] == {
            "total_scans": 1,
            "detected_ingredients": 2,
            "confirmed_ingredients": 1,
            "available_recipes": 1,
            "recently_cooked_recipes": 1,
            "favorite_recipes": 1,
        }
        assert len(body["recent_scans"]) == 1
        assert body["recent_scans"][0]["image_filename"] == "alice.jpg"
