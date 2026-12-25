"""Application settings loaded from environment variables and validated via Pydantic."""

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field, PrivateAttr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Resolve repository root (`c:\Fridge-2-Recipe`) relative to `backend/app/core/config.py`
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT unless already absolute."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


class Settings(BaseSettings):
    """Typed runtime configuration for Fridge2Recipe-AI."""

    model_config = SettingsConfigDict(
        env_file=(
            str(PROJECT_ROOT / ".env"),
            str(PROJECT_ROOT / "backend" / ".env"),
        ),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Fridge2Recipe-AI"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = Field(default=8000, ge=1, le=65535)

    # Security & CORS
    SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, ge=1)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, ge=1)
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    RATE_LIMIT_PER_MINUTE: int = Field(default=60, ge=1)
    AUTH_RATE_LIMIT_PER_MINUTE: int = Field(default=20, ge=1)
    _ephemeral_secret: str = PrivateAttr(default_factory=lambda: secrets.token_urlsafe(48))

    # Databases & Storage
    DATABASE_URL: str = "sqlite:///./data/fridge2recipe.db"
    SQLALCHEMY_ECHO: bool = False
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    RECIPE_DATASET_PATH: Path = Field(
        default=PROJECT_ROOT / "data" / "recipes" / "recipes_starter.json"
    )
    CHROMA_PERSIST_DIR: Path = Field(default=PROJECT_ROOT / "data" / "chromadb")
    STORAGE_DIR: Path = Field(default=PROJECT_ROOT / "storage")
    ML_MODELS_DIR: Path = Field(default=PROJECT_ROOT / "ml_models")
    MAX_UPLOAD_SIZE_MB: int = Field(default=10, ge=1, le=100)
    MAX_IMAGE_DIMENSION: int = Field(default=4096, ge=256, le=16384)

    # Computer Vision (YOLOv8)
    PRELOAD_AI_MODELS: bool = True
    PRELOAD_LLM_ON_STARTUP: bool = True
    ENABLE_CORRECTION_FEEDBACK: bool = True
    YOLO_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "aimodel" / "weights" / "fridge2recipe_yolov8m_best.pt"
    )
    YOLO_FRIDGE_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "smart-fridge-yolo11n" / "best.pt"
    )
    YOLO_PRODUCE_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "yolo" / "fruit_vegetable_yolov8m.pt"
    )
    YOLO_OPEN_VOCAB_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "candidates" / "yoloe-11m-seg.pt"
    )
    YOLO_OPEN_VOCAB_PE_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "yolo" / "yoloe_food_pe.pt"
    )
    YOLO_COCO_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "candidates" / "yolo26n.pt"
    )
    YOLO_CLASS_MAP_PATH: Path = Field(
        default=PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json"
    )
    YOLO_CONFIDENCE_THRESHOLD: float = Field(default=0.50, ge=0.01, le=1.0)
    YOLO_UNCERTAIN_BELOW_CONFIDENCE: float = Field(default=0.65, ge=0.05, le=1.0)
    YOLO_NMS_IOU: float = Field(default=0.45, ge=0.1, le=0.9)

    # Offline Local Visual Crop Verifier (SmolVLM-256M-Instruct)
    SMOLVLM_ENABLED: bool = True
    SMOLVLM_MODEL_DIR: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "vlm" / "models--HuggingFaceTB--SmolVLM-256M-Instruct"
    )
    SMOLVLM_MAX_VERIFICATIONS: int = Field(default=14, ge=1, le=32)
    SMOLVLM_ALLOW_CPU: bool = False

    # Secondary Image Analysis & Verification (Google Gemini Vision API)
    GEMINI_API_KEY: str = ""
    GEMINI_VISION_ENABLED: bool = False
    GEMINI_VISION_MODEL: str = "gemini-3.1-flash-lite"
    GEMINI_FALLBACK_MODELS: str = (
        "gemini-3.1-flash-lite-preview,gemini-flash-lite-latest,gemini-flash-latest"
    )
    GEMINI_TIMEOUT_SECONDS: float = Field(default=12.0, ge=2.0, le=60.0)
    GEMINI_AUTO_ANALYZE_ON_SCAN: bool = False

    # Embeddings & Vector Search
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_CACHE_DIR: Path = Field(default=PROJECT_ROOT / "ml_models" / "embeddings")

    # Local Generative AI (Qwen2-1.5B-Instruct Quantized)
    LLM_MODEL_PATH: Path = Field(
        default=PROJECT_ROOT / "ml_models" / "llm" / "qwen2-1_5b-instruct-q4_k_m.gguf"
    )
    LLM_N_CTX: int = Field(default=4096, ge=512, le=32768)
    LLM_N_THREADS: int = Field(default=4, ge=1, le=64)
    LLM_N_GPU_LAYERS: int = Field(default=0, ge=-1, le=128)
    LLM_MAX_TOKENS: int = Field(default=512, ge=32, le=4096)
    LLM_TEMPERATURE: float = Field(default=0.3, ge=0.0, le=2.0)

    # Hybrid Personalization Weights
    RANK_WEIGHT_INGREDIENTS: float = Field(default=0.50, ge=0.0, le=1.0)
    RANK_WEIGHT_SIMILARITY: float = Field(default=0.30, ge=0.0, le=1.0)
    RANK_WEIGHT_RATING: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_paths_and_weights(self) -> "Settings":
        """Normalize relative paths against PROJECT_ROOT and validate ranking weights."""
        self.DATA_DIR = resolve_project_path(self.DATA_DIR)
        self.RECIPE_DATASET_PATH = resolve_project_path(self.RECIPE_DATASET_PATH)
        self.CHROMA_PERSIST_DIR = resolve_project_path(self.CHROMA_PERSIST_DIR)
        self.STORAGE_DIR = resolve_project_path(self.STORAGE_DIR)
        self.ML_MODELS_DIR = resolve_project_path(self.ML_MODELS_DIR)
        self.YOLO_MODEL_PATH = resolve_project_path(self.YOLO_MODEL_PATH)
        self.YOLO_FRIDGE_MODEL_PATH = resolve_project_path(self.YOLO_FRIDGE_MODEL_PATH)
        self.YOLO_PRODUCE_MODEL_PATH = resolve_project_path(self.YOLO_PRODUCE_MODEL_PATH)
        self.YOLO_OPEN_VOCAB_MODEL_PATH = resolve_project_path(self.YOLO_OPEN_VOCAB_MODEL_PATH)
        self.YOLO_OPEN_VOCAB_PE_PATH = resolve_project_path(self.YOLO_OPEN_VOCAB_PE_PATH)
        self.YOLO_COCO_MODEL_PATH = resolve_project_path(self.YOLO_COCO_MODEL_PATH)
        self.YOLO_CLASS_MAP_PATH = resolve_project_path(self.YOLO_CLASS_MAP_PATH)
        self.SMOLVLM_MODEL_DIR = resolve_project_path(self.SMOLVLM_MODEL_DIR)
        self.EMBEDDING_CACHE_DIR = resolve_project_path(self.EMBEDDING_CACHE_DIR)
        self.LLM_MODEL_PATH = resolve_project_path(self.LLM_MODEL_PATH)

        weight_sum = (
            self.RANK_WEIGHT_INGREDIENTS
            + self.RANK_WEIGHT_SIMILARITY
            + self.RANK_WEIGHT_RATING
        )
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Ranking weights must sum to 1.0 (got {weight_sum:.4f})."
            )

        if self.APP_ENV.lower() == "production" and (
            not self.SECRET_KEY
            or self.SECRET_KEY.startswith("replace-with-")
            or len(self.SECRET_KEY) < 32
        ):
            raise ValueError(
                "SECRET_KEY must be set to a strong random value (>=32 chars) in production."
            )
        if not self.SECRET_KEY or self.SECRET_KEY.startswith("replace-with-"):
            logger.warning(
                "SECRET_KEY is not configured; using an ephemeral per-process secret for %s.",
                self.APP_ENV,
            )
        return self

    @property
    def jwt_secret_key(self) -> str:
        """Return configured SECRET_KEY or an ephemeral random secret in non-production."""
        if self.SECRET_KEY and not self.SECRET_KEY.startswith("replace-with-"):
            return self.SECRET_KEY
        return self._ephemeral_secret

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def gemini_models_priority_list(self) -> list[str]:
        """Return ordered unique Gemini Vision model names with primary model first."""
        raw = [self.GEMINI_VISION_MODEL, *self.GEMINI_FALLBACK_MODELS.split(",")]
        seen: list[str] = []
        for item in raw:
            name = item.strip()
            if name and name not in seen:
                seen.append(name)
        return seen

    @property
    def resolved_database_url(self) -> str:
        """Resolve relative SQLite file URLs against PROJECT_ROOT so CWD does not matter."""
        prefix = "sqlite:///"
        if not self.DATABASE_URL.startswith(prefix):
            return self.DATABASE_URL

        raw_path = self.DATABASE_URL[len(prefix) :]
        if raw_path == ":memory:" or raw_path.startswith("file:"):
            return self.DATABASE_URL

        path_obj = Path(raw_path)
        if not path_obj.is_absolute():
            path_obj = (PROJECT_ROOT / path_obj).resolve()
        return f"sqlite:///{path_obj.as_posix()}"

    @property
    def is_sqlite(self) -> bool:
        """Return True if the configured database backend is SQLite."""
        return self.resolved_database_url.startswith("sqlite:")

    @property
    def max_upload_size_bytes(self) -> int:
        """Return upload size limit in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
