"""ASGI entrypoint so `uvicorn main:app` and `uvicorn app.main:app` both work seamlessly."""

from app.main import app, create_app

__all__ = ["app", "create_app"]
