"""Offline SentenceTransformers configuration and ChromaDB storage helpers."""

from pathlib import Path

from aimodel import AIMODEL_ROOT

PROJECT_ROOT = AIMODEL_ROOT.parent


def get_embedding_model_dir() -> Path:
    """Return local cached SentenceTransformers directory for offline operation."""
    return PROJECT_ROOT / "ml_models" / "embeddings"
