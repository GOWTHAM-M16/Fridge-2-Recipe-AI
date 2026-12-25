"""Phase 11 integration tests: Hybrid personalization, cold-start fallback, and ratings."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def test_cold_start_honesty_ratings_and_personalized_reranking(tmp_path: Path) -> None:
    """Verify cold-start disclosure, 1-5 star ratings, dislikes, and hybrid reranking."""
    db_path = tmp_path / "phase11.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    chroma_dir = tmp_path / "chromadb"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            CHROMA_PERSIST_DIR=chroma_dir,
            SECRET_KEY="phase11-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "taste_user@example.com",
                "username": "taste_user",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}

        # 1. Cold-start user must honestly report cold_start_fallback (no fake history)
        cold_resp = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"ingredients": ["tomato", "onion", "egg"], "limit": 10},
        )
        assert cold_resp.status_code == 200, cold_resp.text
        cold_data = cold_resp.json()
        assert cold_data["personalization_mode"] == "cold_start_fallback"
        assert cold_data["history_signals_count"] == 0
        assert cold_data["weights"] == {
            "ingredients": 0.5,
            "similarity": 0.3,
            "rating": 0.2,
        }

        # Record a view
        assert client.post("/api/v1/recipes/ind_001/view", headers=headers).status_code == 200

        # Invalid star rating (6) rejected with 422
        assert (
            client.post(
                "/api/v1/recipes/ind_001/rate",
                headers=headers,
                json={"rating": 6},
            ).status_code
            == 422
        )

        # Rate 2 Indian curries/egg dishes positively and dislike ind_001
        r1 = client.post(
            "/api/v1/recipes/ind_004/rate",
            headers=headers,
            json={"rating": 5, "is_favorite": True, "review_text": "Creamy and delicious"},
        )
        assert r1.status_code == 200
        assert r1.json()["is_favorite"] is True

        r2 = client.post(
            "/api/v1/recipes/ind_016/rate",
            headers=headers,
            json={"rating": 5, "is_favorite": True},
        )
        assert r2.status_code == 200

        # Dislike ind_001 (Masala Omelette) even though user has egg/tomato/onion
        r_dis = client.post(
            "/api/v1/recipes/ind_001/rate",
            headers=headers,
            json={"rating": 1, "is_disliked": True},
        )
        assert r_dis.status_code == 200
        assert r_dis.json()["is_favorite"] is False
        assert r_dis.json()["is_disliked"] is True

        # Detailed ratings list hydrated with recipe names
        detailed = client.get("/api/v1/ratings/me", headers=headers)
        assert detailed.status_code == 200
        assert len(detailed.json()) == 3
        assert any(item["recipe_name"] == "Palak Paneer" for item in detailed.json())

        # 2. Personalized recommendations now activate and demote disliked recipe
        pers_resp = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"ingredients": ["tomato", "onion", "egg"], "limit": 200},
        )
        assert pers_resp.status_code == 200, pers_resp.text
        pers_data = pers_resp.json()
        assert pers_data["personalization_mode"] == "personalized"
        assert pers_data["history_signals_count"] >= 3

        ranked_ids = [item["match"]["recipe"]["id"] for item in pers_data["items"]]
        # Disliked recipe ind_001 must be pushed below non-disliked recipes (e.g. ind_016)
        assert ranked_ids.index("ind_016") < ranked_ids.index("ind_001")

        # 3. Confirmed fridge image ingredients yield CAN_MAKE_NOW at top before 0%-match recipes
        img_recs = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"ingredients": ["apple", "orange"], "limit": 20},
        )
        assert img_recs.status_code == 200
        img_data = img_recs.json()
        assert img_data["counts_by_status"]["CAN_MAKE_NOW"] >= 2
        assert img_data["items"][0]["match"]["match_status"] == "CAN_MAKE_NOW"
        assert img_data["items"][0]["ingredient_score"] == 1.0
