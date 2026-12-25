"""Health check routes for service and database readiness verification."""

from typing import Annotated

import psutil
import torch
from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_db
from app.core.config import Settings
from app.db.session import check_database_connection
from app.models.recipe import Recipe
from app.schemas.health import HealthResponse, ReadinessModelsResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description="Returns application metadata and live SQLite database connectivity status.",
)
def health_check(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> HealthResponse | JSONResponse:
    """Return real runtime health and SQLite readiness status."""
    db_ok = check_database_connection(request.app.state.session_factory)
    payload = HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        version=settings.APP_VERSION,
        api_prefix=settings.API_V1_PREFIX,
        database="connected" if db_ok else "unavailable",
    )
    if not db_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    return payload


@router.get(
    "/health/models",
    response_model=ReadinessModelsResponse,
    summary="Local AI model initialization status",
)
def model_readiness(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> ReadinessModelsResponse:
    """Report which local AI models are loaded in memory and recipe count."""
    registry = request.app.state.ai_registry
    recipes_count = int(db.scalar(select(func.count()).select_from(Recipe)) or 0)
    cuda_ok = torch.cuda.is_available()
    vram_mb = round(torch.cuda.memory_allocated() / 1048576.0, 2) if cuda_ok else 0.0
    rss_mb = round(psutil.Process().memory_info().rss / 1048576.0, 2)
    return ReadinessModelsResponse(
        yolo_loaded=registry.detector.is_loaded,
        embedding_model_loaded=registry.vector_store.is_model_loaded,
        llm_loaded=registry.llm.is_loaded,
        recipes_seeded=recipes_count,
        cuda_available=cuda_ok,
        vision_device=getattr(registry.detector, "_device", "cpu"),
        gpu_vram_allocated_mb=vram_mb,
        process_rss_mb=rss_mb,
    )
