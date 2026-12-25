"""Local GGUF language-model lookup helpers for offline cooking assistance."""

from pathlib import Path

from aimodel import AIMODEL_ROOT

PROJECT_ROOT = AIMODEL_ROOT.parent


def get_local_llm_path() -> Path:
    """Return the local Qwen2-1.5B-Instruct Q4_K_M GGUF weights path."""
    return PROJECT_ROOT / "ml_models" / "llm" / "qwen2-1_5b-instruct-q4_k_m.gguf"
