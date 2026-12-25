"""Phase 8 integration tests: Recipe seeding, dietary filtering, and scan-based matching."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.main import create_app
from app.repositories.recipe_repository import RecipeRepository


def _jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(210, 200, 190)).save(buf, format="JPEG")
    return buf.getvalue()


def test_recipe_catalog_filters_and_confirmed_inventory_matching(tmp_path: Path) -> None:
    """Verify idempotent seeding, dietary filters, and confirmed-only scan matching."""
    db_path = tmp_path / "phase8.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="phase8-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        # Startup seeded >= 100 recipes; calling seed again is idempotent
        with app.state.session_factory() as session:
            repo = RecipeRepository(session)
            assert repo.seed_from_json(PROJECT_ROOT / "data" / "recipes" / "recipes_starter.json") == 0

        list_resp = client.get("/api/v1/recipes", params={"dietary": ["vegan"], "cuisine": "Indian"})
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["total"] >= 10
        for item in body["items"]:
            assert "vegan" in item["dietary_tags"]
            assert item["cuisine"] == "Indian"
            assert item["nutrition_status"] == "unavailable"
            assert item["nutrition"] is None

        detail_resp = client.get("/api/v1/recipes/ind_001")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["name"] == "Masala Omelette"
        assert detail_resp.json()["nutrition_status"] == "unavailable"

        # Register user, create scan with unconfirmed cucumber and confirmed cucumber+lemon
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "chef_match@example.com",
                "username": "chef_match",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}

        scan = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _jpeg_bytes(), "image/jpeg")},
        ).json()
        scan_id = scan["id"]

        # Confirm cucumber & lemon, leave egg unconfirmed!
        client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=headers,
            json={"name": "cucumber", "is_confirmed": True, "source": "manual"},
        )
        client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=headers,
            json={"name": "lemon", "is_confirmed": True, "source": "manual"},
        )
        client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=headers,
            json={"name": "egg", "is_confirmed": False, "source": "yolo", "confidence": 0.55},
        )

        match_resp = client.post(
            "/api/v1/recipes/match",
            headers=headers,
            json={
                "scan_id": scan_id,
                "include_pantry": False,
                "match_status_filter": "CAN_MAKE_NOW",
            },
        )
        assert match_resp.status_code == 200
        m_data = match_resp.json()
        assert set(m_data["used_ingredients"]) == {"cucumber", "lemon"}
        # intl_063 ("Cucumber Mint Lemon Detox Water") needs only cucumber & lemon!
        matched_ids = {m["recipe"]["id"] for m in m_data["items"]}
        assert "intl_063" in matched_ids
        # Recipes requiring unconfirmed "egg" MUST NOT be marked CAN_MAKE_NOW
        assert "ind_001" not in matched_ids
