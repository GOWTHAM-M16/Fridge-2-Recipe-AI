"""Phase 14 end-to-end integration test exercising the complete Fridge2Recipe-AI workflow."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def _sample_fridge_jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 480), color=(235, 240, 230)).save(buf, format="JPEG")
    return buf.getvalue()


def test_complete_user_journey_across_all_local_ai_modules(tmp_path: Path) -> None:
    """Verify full E2E flow: auth -> scan -> crop -> inventory -> match -> search -> Qwen2 -> cook -> rate -> logout."""
    db_path = tmp_path / "e2e.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    chroma_dir = tmp_path / "chromadb"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            CHROMA_PERSIST_DIR=chroma_dir,
            LLM_MODEL_PATH=PROJECT_ROOT / "ml_models" / "llm" / "qwen2-1_5b-instruct-q4_k_m.gguf",
            LLM_MAX_TOKENS=128,
            SECRET_KEY="phase14-e2e-secret-key-at-least-32-chars!",
            PRELOAD_AI_MODELS=True,
        )
    )

    with TestClient(app) as client:
        # 1. Verify all local AI models loaded once on startup
        readiness = client.get("/api/v1/health/models")
        assert readiness.status_code == 200
        models_state = readiness.json()
        assert models_state["yolo_loaded"] is True
        assert models_state["embedding_model_loaded"] is True
        assert models_state["llm_loaded"] is True
        assert models_state["recipes_seeded"] >= 100

        # 2. Register and update dietary profile
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "e2e_chef@example.com",
                "username": "e2e_chef",
                "password": "StrongPassword1",
                "full_name": "Priya Nair",
            },
        )
        assert reg.status_code == 201
        tokens = reg.json()["tokens"]
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        prof = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"dietary_preferences": ["vegetarian", "gluten-free"]},
        )
        assert prof.status_code == 200

        # 3. Upload fridge scan (OpenCV + YOLOv8)
        scan = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _sample_fridge_jpeg(), "image/jpeg")},
        ).json()
        scan_id = scan["id"]

        # 4. Run crop-detect on a drawn region, then add & confirm real ingredients + pantry
        crop = client.post(
            f"/api/v1/scans/{scan_id}/crop-detect",
            headers=headers,
            json={"bbox": {"x_min": 50, "y_min": 50, "x_max": 250, "y_max": 250}},
        )
        assert crop.status_code == 200

        for ing_name in ("egg", "onion", "tomato"):
            added = client.post(
                f"/api/v1/scans/{scan_id}/ingredients",
                headers=headers,
                json={"name": ing_name, "is_confirmed": True, "source": "manual"},
            )
            assert added.status_code == 201

        pantry_salt = client.post(
            "/api/v1/pantry",
            headers=headers,
            json={"name": "salt", "is_available": True},
        )
        pantry_oil = client.post(
            "/api/v1/pantry",
            headers=headers,
            json={"name": "oil", "is_available": True},
        )
        assert pantry_salt.status_code == 201
        assert pantry_oil.status_code == 201

        # 5. Cold-start personalized recommendation check against confirmed scan inventory
        recs_cold = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"scan_id": scan_id, "dietary_filters": ["vegetarian", "gluten-free"]},
        ).json()
        assert recs_cold["personalization_mode"] == "cold_start_fallback"
        can_make_ids = [
            item["match"]["recipe"]["id"]
            for item in recs_cold["items"]
            if item["match"]["match_status"] == "CAN_MAKE_NOW"
        ]
        assert "ind_001" in can_make_ids  # Masala Omelette

        # 6. Semantic search via ChromaDB & MiniLM
        sem = client.get(
            "/api/v1/recipes/search",
            params={"q": "indian spiced omelette breakfast", "top_k": 5},
        ).json()
        assert len(sem["items"]) == 5

        # 7. Grounded Qwen2 assistance
        assist = client.post(
            "/api/v1/recipes/ind_001/assist",
            headers=headers,
            json={"scan_id": scan_id, "mode": "explain"},
        )
        assert assist.status_code == 200
        assert assist.json()["llm_available"] is True

        # 8. Cook-Along lifecycle + completion + rating
        assert client.post("/api/v1/cook-along/ind_001/start", headers=headers).status_code == 200
        assert (
            client.patch(
                "/api/v1/cook-along/ind_001/progress",
                headers=headers,
                json={"current_step": 1, "completed_steps": [0]},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/cook-along/ind_001/complete",
                headers=headers,
                json={"completed_steps": [0, 1, 2], "rating": 5, "review_text": "Great!"},
            ).status_code
            == 200
        )

        # Rate a second dish to unlock personalized mode
        assert (
            client.post(
                "/api/v1/recipes/ind_035/rate",
                headers=headers,
                json={"rating": 5, "is_favorite": True},
            ).status_code
            == 200
        )

        recs_pers = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"scan_id": scan_id},
        ).json()
        assert recs_pers["personalization_mode"] == "personalized"

        # 9. Verify Dashboard summary counts reflect real activity
        dash = client.get("/api/v1/users/me/dashboard", headers=headers).json()["stats"]
        assert dash["total_scans"] == 1
        assert dash["confirmed_ingredients"] >= 3
        assert dash["recently_cooked_recipes"] == 1
        assert dash["favorite_recipes"] == 1

        # 10. Secure logout revokes JWT tokens
        logout = client.post(
            "/api/v1/auth/logout",
            headers=headers,
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert logout.status_code == 200
        assert client.get("/api/v1/users/me", headers=headers).status_code == 401
