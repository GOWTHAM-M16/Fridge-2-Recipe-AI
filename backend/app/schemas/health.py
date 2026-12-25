"""Health check response schema."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema returned by the `/health` endpoint."""

    status: str
    app_name: str
    environment: str
    version: str
    api_prefix: str
    database: str


class ReadinessModelsResponse(BaseModel):
    """Local AI runtime readiness and hardware telemetry status (no secrets exposed)."""

    yolo_loaded: bool
    embedding_model_loaded: bool
    llm_loaded: bool
    recipes_seeded: int
    cuda_available: bool = False
    vision_device: str = "cpu"
    gpu_vram_allocated_mb: float = 0.0
    process_rss_mb: float = 0.0
