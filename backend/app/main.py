"""FastAPI application factory and entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from app.ai.registry import AIRegistry
from app.api.v1 import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import SecurityAndTimingMiddleware
from app.core.rate_limit import SlidingWindowRateLimiter
from app.db.init_db import ensure_database_at_head
from app.db.session import (
    check_database_connection,
    create_session_factory,
    create_sqlalchemy_engine,
)
from app.repositories.recipe_repository import RecipeRepository

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    settings: Settings = app.state.settings
    logger.info("Starting %s (%s)", settings.APP_NAME, settings.APP_ENV)
    if check_database_connection(app.state.session_factory):
        logger.info("Database connection verified (%s)", settings.resolved_database_url)
        try:
            if ensure_database_at_head(settings):
                logger.info("Applied pending Alembic migrations automatically.")
            with app.state.session_factory() as session:
                repo = RecipeRepository(session)
                repo.seed_from_json(settings.RECIPE_DATASET_PATH)
                if settings.PRELOAD_AI_MODELS:
                    seeded_recipes = repo.list_all_ordered()
                    app.state.ai_registry.warm_up_embeddings(seeded_recipes)
        except (SQLAlchemyError, OSError, ValueError) as exc:
            logger.warning("Recipe startup seed skipped (tables may not be migrated yet): %s", exc)
    else:
        logger.warning("Database connection check failed during startup")
    if settings.PRELOAD_AI_MODELS:
        app.state.ai_registry.warm_up_vision()
        if settings.PRELOAD_LLM_ON_STARTUP:
            app.state.ai_registry.warm_up_llm()
    try:
        yield
    finally:
        logger.info("Shutting down %s", settings.APP_NAME)
        app.state.ai_registry.detector.unload_model()
        app.state.ai_registry.vector_store.unload_model()
        app.state.ai_registry.llm.unload_model()
        app.state.engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    configure_logging(debug=active_settings.DEBUG)

    engine = create_sqlalchemy_engine(active_settings)
    session_factory = create_session_factory(engine)

    application = FastAPI(
        title=active_settings.APP_NAME,
        version=active_settings.APP_VERSION,
        description="Local-first AI refrigerator scanner and personalized recipe engine.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{active_settings.API_V1_PREFIX}/openapi.json",
        lifespan=lifespan,
    )

    application.state.settings = active_settings
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.auth_rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
    application.state.api_rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
    application.state.ai_registry = AIRegistry(active_settings)

    register_exception_handlers(application)
    application.add_middleware(SecurityAndTimingMiddleware)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(api_router, prefix=active_settings.API_V1_PREFIX)
    return application


app = create_app()
