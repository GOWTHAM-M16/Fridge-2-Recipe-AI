"""Phase 9 integration tests: all-MiniLM-L6-v2 embeddings, ChromaDB deduplication, and search."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.ai.vector_store import RecipeVectorStore
from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app
from app.repositories.recipe_repository import RecipeRepository


def test_chroma_sync_avoids_duplicate_embeddings_and_ranks_semantics(tmp_path: Path) -> None:
    """Verify MiniLM embeddings persist in ChromaDB without regeneration and retrieve accurately."""
    db_path = tmp_path / "phase9.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    chroma_dir = tmp_path / "chromadb"
    upgrade_database("head", database_url=db_url)

    settings = Settings(
        DATABASE_URL=db_url,
        CHROMA_PERSIST_DIR=chroma_dir,
        SECRET_KEY="phase9-secret-key-at-least-32-chars-ok",
        PRELOAD_AI_MODELS=False,
    )

    app = create_app(settings)
    with TestClient(app) as client:
        with app.state.session_factory() as session:
            recipes = RecipeRepository(session).list_all_ordered()
            assert len(recipes) >= 100

        store = RecipeVectorStore(settings)
        first_sync = store.sync_recipes(recipes)
        assert first_sync["upserted"] == len(recipes)
        assert first_sync["skipped"] == 0

        # Second sync must skip all unchanged recipes (no duplicate embedding generation)
        second_sync = store.sync_recipes(recipes)
        assert second_sync["upserted"] == 0
        assert second_sync["skipped"] == len(recipes)

        # Semantic search query for spinach paneer should retrieve Palak Paneer near the top
        search_resp = client.get(
            "/api/v1/recipes/search",
            params={"q": "creamy indian spinach paneer curry", "top_k": 5},
        )
        assert search_resp.status_code == 200, search_resp.text
        data = search_resp.json()
        assert data["retrieval_ms"] >= 0.0
        assert len(data["items"]) == 5
        top_ids = [hit["recipe"]["id"] for hit in data["items"]]
        assert "ind_004" in top_ids
        assert 0.0 <= data["items"][0]["similarity_score"] <= 1.0

        # Ingredient-filtered semantic search
        filtered_resp = client.get(
            "/api/v1/recipes/search",
            params={"q": "quick breakfast", "ingredient": "egg", "dietary": ["gluten-free"]},
        )
        assert filtered_resp.status_code == 200
        assert len(filtered_resp.json()["items"]) >= 1

        # Similar recipe lookup must exclude the anchor recipe itself
        sim_resp = client.get("/api/v1/recipes/ind_004/similar", params={"top_k": 4})
        assert sim_resp.status_code == 200
        sim_items = sim_resp.json()["items"]
        assert len(sim_items) == 4
        assert all(item["recipe"]["id"] != "ind_004" for item in sim_items)
