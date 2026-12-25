"""Sentence Transformers (all-MiniLM-L6-v2) and ChromaDB persistent vector store."""

import gc
import hashlib
import logging
import os
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

from app.core.config import Settings
from app.models.recipe import Recipe

logger = logging.getLogger(__name__)

COLLECTION_NAME = "fridge2recipe_recipes"


@dataclass(slots=True)
class VectorHit:
    """Single semantic search hit with cosine similarity score in `[0.0, 1.0]`."""

    recipe_id: str
    similarity: float
    metadata: dict[str, Any]


@dataclass(slots=True)
class VectorSearchResult:
    """Result returned by ChromaDB semantic queries."""

    hits: list[VectorHit]
    retrieval_ms: float


def build_recipe_document(recipe: Recipe) -> str:
    """Build deterministic semantic text combining name, category, cuisine, description, and ingredients."""
    ingredient_names = ", ".join(
        str(item.get("name", "")).strip()
        for item in (recipe.ingredients or [])
        if str(item.get("name", "")).strip()
    )
    tags = ", ".join(recipe.dietary_tags or [])
    return (
        f"Recipe: {recipe.name}. "
        f"Category: {recipe.category}. Cuisine: {recipe.cuisine}. "
        f"Description: {recipe.description} "
        f"Ingredients: {ingredient_names}. "
        f"Dietary tags: {tags or 'general'}."
    )


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest for deduplicating vector embeddings across restarts."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RecipeVectorStore:
    """Persistent ChromaDB store powered by local all-MiniLM-L6-v2 embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.EMBEDDING_MODEL_NAME
        self.cache_dir = settings.EMBEDDING_CACHE_DIR
        self.persist_dir = settings.CHROMA_PERSIST_DIR
        self._model = None
        self._client = None
        self._collection = None
        self._load_lock = Lock()
        self._chroma_lock = Lock()

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        with self._chroma_lock:
            if self._collection is not None:
                return self._collection
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection

    def load_model(self) -> None:
        """Load SentenceTransformer all-MiniLM-L6-v2 once in a thread-safe manner."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            local_model_dir = (self.settings.ML_MODELS_DIR / self.model_name).resolve()
            if (local_model_dir / "modules.json").is_file():
                logger.info(
                    "Loading local embedding model directly from %s on device=%s (offline)",
                    local_model_dir,
                    device,
                )
                self._model = SentenceTransformer(
                    str(local_model_dir),
                    device=device,
                    local_files_only=True,
                )
            else:
                safe_repo = self.model_name.replace("/", "--")
                has_local_cache = any(
                    self.cache_dir.glob(f"models--*{safe_repo}*/snapshots/*")
                )
                logger.info(
                    "Loading embedding model %s on device=%s (cache=%s, local_only=%s)",
                    self.model_name,
                    device,
                    self.cache_dir,
                    has_local_cache,
                )
                self._model = SentenceTransformer(
                    self.model_name,
                    cache_folder=str(self.cache_dir),
                    device=device,
                    local_files_only=has_local_cache,
                )
            logger.info("Embedding model %s loaded successfully.", self.model_name)

    def unload_model(self) -> None:
        """Unload embedding model weights and release CUDA cache safely."""
        with self._load_lock:
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into L2-normalized embedding vectors."""
        if not texts:
            return []
        if not self.is_model_loaded:
            self.load_model()
        assert self._model is not None
        vectors = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def sync_recipes(self, recipes: list[Recipe], *, force: bool = False) -> dict[str, int]:
        """Initialize or incrementally update ChromaDB embeddings without duplicate work."""
        collection = self._get_collection()
        existing = collection.get(include=["metadatas"])
        existing_ids: list[str] = existing.get("ids") or []
        existing_metas: list[dict[str, Any]] = existing.get("metadatas") or []
        existing_hash_by_id = {
            rid: (meta or {}).get("content_hash", "")
            for rid, meta in zip(existing_ids, existing_metas, strict=False)
        }

        target_ids = {r.id for r in recipes}
        stale_ids = [rid for rid in existing_ids if rid not in target_ids]
        if stale_ids:
            collection.delete(ids=stale_ids)

        docs_to_upsert: list[str] = []
        ids_to_upsert: list[str] = []
        metas_to_upsert: list[dict[str, Any]] = []

        for recipe in recipes:
            doc = build_recipe_document(recipe)
            doc_hash = compute_content_hash(doc)
            if not force and existing_hash_by_id.get(recipe.id) == doc_hash:
                continue

            ids_to_upsert.append(recipe.id)
            docs_to_upsert.append(doc)
            metas_to_upsert.append(
                {
                    "recipe_id": recipe.id,
                    "name": recipe.name,
                    "category": recipe.category,
                    "cuisine": recipe.cuisine,
                    "difficulty": recipe.difficulty,
                    "total_time_minutes": int(recipe.prep_time_minutes + recipe.cook_time_minutes),
                    "dietary_tags": ",".join(recipe.dietary_tags or []),
                    "content_hash": doc_hash,
                }
            )

        upserted = 0
        if ids_to_upsert:
            embeddings = self.encode_texts(docs_to_upsert)
            collection.upsert(
                ids=ids_to_upsert,
                documents=docs_to_upsert,
                embeddings=embeddings,
                metadatas=metas_to_upsert,
            )
            upserted = len(ids_to_upsert)

        skipped = len(recipes) - upserted
        logger.info(
            "ChromaDB recipe sync complete: upserted=%d deleted=%d skipped=%d",
            upserted,
            len(stale_ids),
            skipped,
        )
        return {"upserted": upserted, "deleted": len(stale_ids), "skipped": skipped}

    def semantic_search(
        self,
        query_text: str,
        *,
        top_k: int = 20,
        category: str | None = None,
        cuisine: str | None = None,
    ) -> VectorSearchResult:
        """Query ChromaDB by semantic similarity with optional metadata filtering."""
        start = time.perf_counter()
        collection = self._get_collection()
        total_docs = collection.count()
        if total_docs == 0 or not query_text.strip():
            return VectorSearchResult(hits=[], retrieval_ms=0.0)

        where_clauses: list[dict[str, Any]] = []
        if category:
            where_clauses.append({"category": category})
        if cuisine:
            where_clauses.append({"cuisine": cuisine})
        where_filter: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where_filter = where_clauses[0]
        elif len(where_clauses) > 1:
            where_filter = {"$and": where_clauses}

        query_embedding = self.encode_texts([query_text])[0]
        n_results = min(top_k, total_docs)
        res = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]

        hits = [
            VectorHit(
                recipe_id=str(rid),
                similarity=round(max(0.0, min(1.0, 1.0 - float(dist))), 4),
                metadata=meta or {},
            )
            for rid, dist, meta in zip(ids, distances, metadatas, strict=False)
        ]
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return VectorSearchResult(hits=hits, retrieval_ms=elapsed_ms)

    def find_similar_recipes(self, recipe_id: str, *, top_k: int = 6) -> VectorSearchResult:
        """Retrieve recipes semantically similar to `recipe_id` using its stored embedding."""
        start = time.perf_counter()
        collection = self._get_collection()
        total_docs = collection.count()
        if total_docs <= 1:
            return VectorSearchResult(hits=[], retrieval_ms=0.0)

        stored = collection.get(ids=[recipe_id], include=["embeddings"])
        embeddings = stored.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return VectorSearchResult(hits=[], retrieval_ms=0.0)

        anchor_vec = list(embeddings[0])
        n_results = min(top_k + 1, total_docs)
        res = collection.query(
            query_embeddings=[anchor_vec],
            n_results=n_results,
            include=["metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]

        hits: list[VectorHit] = []
        for rid, dist, meta in zip(ids, distances, metadatas, strict=False):
            if str(rid) == recipe_id:
                continue
            hits.append(
                VectorHit(
                    recipe_id=str(rid),
                    similarity=round(max(0.0, min(1.0, 1.0 - float(dist))), 4),
                    metadata=meta or {},
                )
            )
            if len(hits) >= top_k:
                break

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return VectorSearchResult(hits=hits, retrieval_ms=elapsed_ms)

    def compute_preference_similarities(
        self,
        *,
        positive_recipe_ids: list[str],
        candidate_recipe_ids: list[str],
    ) -> tuple[dict[str, float], float]:
        """Compute cosine similarity between candidates and user's mean positive taste vector."""
        start = time.perf_counter()
        if not positive_recipe_ids or not candidate_recipe_ids:
            return {}, 0.0

        collection = self._get_collection()
        unique_ids = list(dict.fromkeys([*positive_recipe_ids, *candidate_recipe_ids]))
        stored = collection.get(ids=unique_ids, include=["embeddings"])
        ids = stored.get("ids") or []
        embeddings = stored.get("embeddings")
        if embeddings is None or len(ids) == 0:
            return {}, 0.0

        vec_map = {str(rid): np.asarray(vec, dtype=np.float32) for rid, vec in zip(ids, embeddings, strict=False)}
        pos_vecs = [vec_map[rid] for rid in positive_recipe_ids if rid in vec_map]
        if not pos_vecs:
            return {}, 0.0

        taste_vec = np.mean(pos_vecs, axis=0)
        norm = float(np.linalg.norm(taste_vec))
        if norm <= 1e-8:
            return {}, 0.0
        taste_vec = taste_vec / norm

        scores: dict[str, float] = {}
        for cid in candidate_recipe_ids:
            cvec = vec_map.get(cid)
            if cvec is None:
                continue
            cnorm = float(np.linalg.norm(cvec))
            if cnorm <= 1e-8:
                continue
            cos = float(np.dot(taste_vec, cvec / cnorm))
            scores[cid] = round(max(0.0, min(1.0, (cos + 1.0) / 2.0)), 4)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return scores, elapsed_ms
