"""Phase 10 integration tests: Local Qwen2-1.5B GGUF inference and graceful fallback."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def test_recipe_assist_with_real_qwen2_or_graceful_unavailable_fallback(tmp_path: Path) -> None:
    """Verify `/recipes/{id}/assist` runs grounded local Qwen2 (if present) and handles fallback."""
    db_path = tmp_path / "phase10.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    # First verify fallback behavior when model path does not exist
    fallback_app = create_app(
        Settings(
            DATABASE_URL=db_url,
            LLM_MODEL_PATH=tmp_path / "nonexistent.gguf",
            SECRET_KEY="phase10-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(fallback_app) as client:
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "qwen_user@example.com",
                "username": "qwen_user",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}

        # Recipe retrieval and matching continue working smoothly even when LLM is missing
        assert client.get("/api/v1/recipes/ind_001").status_code == 200

        fb_resp = client.post(
            "/api/v1/recipes/ind_001/assist",
            headers=headers,
            json={"mode": "explain"},
        )
        assert fb_resp.status_code == 200
        fb_data = fb_resp.json()
        assert fb_data["llm_available"] is False
        assert fb_data["recipe_id"] == "ind_001"
        assert fb_data["missing_ingredients"]

    # Now test real local Qwen2-1.5B GGUF inference if weights exist on disk
    gguf_path = PROJECT_ROOT / "ml_models" / "llm" / "qwen2-1_5b-instruct-q4_k_m.gguf"
    if gguf_path.is_file():
        real_app = create_app(
            Settings(
                DATABASE_URL=db_url,
                LLM_MODEL_PATH=gguf_path,
                LLM_MAX_TOKENS=160,
                SECRET_KEY="phase10-real-secret-key-32-chars-ok!",
                PRELOAD_AI_MODELS=False,
            )
        )
        with TestClient(real_app) as client:
            login = client.post(
                "/api/v1/auth/login",
                json={"email": "qwen_user@example.com", "password": "Password123"},
            ).json()
            headers = {"Authorization": f"Bearer {login['tokens']['access_token']}"}

            real_resp = client.post(
                "/api/v1/recipes/ind_001/assist",
                headers=headers,
                json={"mode": "qa", "question": "How long should I cook the omelette?"},
            )
            assert real_resp.status_code == 200, real_resp.text
            data = real_resp.json()
            assert data["llm_available"] is True
            assert data["model_name"] == "qwen2-1_5b-instruct-q4_k_m.gguf"
            assert data["generation_ms"] > 0.0
            assert len(data["summary"]) > 0
