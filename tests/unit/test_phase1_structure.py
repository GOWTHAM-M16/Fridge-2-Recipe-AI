"""Project structure, configuration and backend health checks."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_expected_directory_structure_exists() -> None:
    """Verify the source directories, entry points and demo assets in a fresh checkout."""
    expected_dirs = [
        "backend/app/api/v1",
        "backend/app/core",
        "backend/app/db",
        "backend/app/models",
        "backend/app/schemas",
        "backend/app/repositories",
        "backend/app/services",
        "backend/app/ai",
        "frontend/public/images/recipes",
        "frontend/src/api",
        "frontend/src/components",
        "frontend/src/context",
        "frontend/src/hooks",
        "frontend/src/pages",
        "frontend/src/utils",
        "aimodel/detection",
        "aimodel/vision",
        "aimodel/embeddings",
        "aimodel/llm",
        "aimodel/preprocessing",
        "aimodel/training",
        "aimodel/evaluation",
        "aimodel/weights",
        "data/recipes",
        "data/mappings",
        "data/chromadb",
        "ml_models/yolo",
        "ml_models/llm",
        "ml_models/embeddings",
        "storage/uploads",
        "storage/crops",
        "docs",
        "scripts",
        "tests/fixtures/fridge",
        "tests/unit",
        "tests/integration",
    ]
    for rel_path in expected_dirs:
        assert (PROJECT_ROOT / rel_path).is_dir(), f"Missing directory: {rel_path}"
    for rel_file in [
        "backend/main.py",
        "backend/requirements.txt",
        "backend/app/db/session.py",
        "backend/app/db/init_db.py",
        "frontend/src/api/client.js",
        "frontend/src/utils/recipeImages.js",
        "tests/fixtures/fridge/test_fridge.jpg",
        "docs/architecture.md",
    ]:
        assert (PROJECT_ROOT / rel_file).is_file(), f"Missing file: {rel_file}"


def test_root_config_and_docs_files_exist() -> None:
    """Verify root configuration templates and documentation exist."""
    for filename in [".env.example", ".gitignore", "README.md"]:
        file_path = PROJECT_ROOT / filename
        assert file_path.is_file(), f"Missing file: {filename}"
        assert file_path.read_text(encoding="utf-8").strip(), f"Empty file: {filename}"


def test_settings_parses_cors_origins() -> None:
    """Verify Settings properly splits comma-separated CORS origins."""
    settings = Settings(CORS_ORIGINS="http://localhost:5173, http://127.0.0.1:5173 ")
    assert settings.cors_origins_list == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_health_endpoint_returns_ok() -> None:
    """Verify the FastAPI skeleton initializes and serves `/api/v1/health`."""
    app = create_app(Settings(PRELOAD_AI_MODELS=False))
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "Fridge2Recipe-AI"
    assert payload["api_prefix"] == "/api/v1"
    assert payload["version"] == "0.1.0"
