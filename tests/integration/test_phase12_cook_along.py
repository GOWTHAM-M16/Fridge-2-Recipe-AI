"""Phase 12 integration tests: Cook-Along progress tracking, timers, and post-cook ratings."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app
from app.services.cook_along_service import extract_step_timer_seconds


def test_timer_extraction_and_cook_along_lifecycle(tmp_path: Path) -> None:
    """Verify timer parsing, step tracking, completion, and post-cook rating integration."""
    assert extract_step_timer_seconds("Simmer covered for 10 minutes until soft.") == 600
    assert extract_step_timer_seconds("Stir-fry garlic 30 seconds.") == 30
    assert extract_step_timer_seconds("Dice onions finely.") is None

    db_path = tmp_path / "phase12.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            SECRET_KEY="phase12-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "cook_along@example.com",
                "username": "cook_along",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}

        # Start Cook-Along session for Masala Omelette (ind_001)
        start_resp = client.post("/api/v1/cook-along/ind_001/start", headers=headers)
        assert start_resp.status_code == 200
        sess = start_resp.json()
        assert sess["current_step"] == 0
        assert sess["total_steps"] == 3
        assert sess["activity_type"] == "cook_along_started"
        assert any(t is not None for t in sess["suggested_step_timers_seconds"])

        # Out-of-range step index rejected with 422
        bad_step = client.patch(
            "/api/v1/cook-along/ind_001/progress",
            headers=headers,
            json={"current_step": 99, "completed_steps": [0]},
        )
        assert bad_step.status_code == 422

        # Advance to step 1
        prog_resp = client.patch(
            "/api/v1/cook-along/ind_001/progress",
            headers=headers,
            json={"current_step": 1, "completed_steps": [0]},
        )
        assert prog_resp.status_code == 200
        assert prog_resp.json()["current_step"] == 1
        assert prog_resp.json()["completed_steps"] == [0]

        # Complete session with 5-star rating
        comp_resp = client.post(
            "/api/v1/cook-along/ind_001/complete",
            headers=headers,
            json={"completed_steps": [0, 1, 2], "rating": 5, "review_text": "Fluffy and quick!"},
        )
        assert comp_resp.status_code == 200
        assert comp_resp.json()["activity_type"] == "cook_along_completed"

        # History reflects completed session and dashboard recently_cooked == 1
        hist = client.get("/api/v1/cook-along/history", headers=headers).json()
        assert len(hist) == 1
        assert hist[0]["recipe_name"] == "Masala Omelette"

        dash = client.get("/api/v1/users/me/dashboard", headers=headers).json()
        assert dash["stats"]["recently_cooked_recipes"] == 1
