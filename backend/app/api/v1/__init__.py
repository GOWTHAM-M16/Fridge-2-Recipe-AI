"""API v1 routers."""

from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.cook_along import router as cook_along_router
from app.api.v1.health import router as health_router
from app.api.v1.pantry import router as pantry_router
from app.api.v1.recipes import router as recipes_router
from app.api.v1.recommendations import router as recommendations_router
from app.api.v1.scans import router as scans_router
from app.api.v1.users import router as users_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(auth_router)
api_router.include_router(users_router)
api_router.include_router(scans_router)
api_router.include_router(pantry_router)
api_router.include_router(recipes_router)
api_router.include_router(recommendations_router)
api_router.include_router(cook_along_router)
