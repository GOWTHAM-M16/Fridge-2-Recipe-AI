"""Integration tests for database migration auto-recovery, persistence, and error resilience."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.db.session import create_sqlalchemy_engine
from app.main import create_app


def _sample_jpg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 480), color=(110, 160, 100)).save(buf, format="JPEG")
    return buf.getvalue()


def test_auto_upgrade_preserves_existing_records_and_label_edits_persist(tmp_path: Path) -> None:
    """Verify startup auto-upgrades older schemas non-destructively and label edits survive refresh."""
    db_path = tmp_path / "legacy_upgrade.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    # Initialize at earlier revision before detection_feedback table existed
    upgrade_database("7c2e9a4b1f10", database_url=db_url)
    app_pre = create_app(Settings(DATABASE_URL=db_url, STORAGE_DIR=tmp_path / "storage", PRELOAD_AI_MODELS=False))
    with TestClient(app_pre) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "legacy@example.com", "username": "legacyuser", "password": "StrongPassword1"},
        ).json()
        headers = {"Authorization": f"Bearer {reg['tokens']['access_token']}"}
        scan = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _sample_jpg(), "image/jpeg")},
        ).json()
        # Note: manual ingredient post on un-migrated feedback schema must NOT wipe data later
        # Insert directly via alembic upgrade next:

    # Boot app at current code version -> lifespan auto-applies 8d4f2b1c9e01 without deleting scan!
    app_cur = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="resilience-test-secret-key-length-32",
            PRELOAD_AI_MODELS=False,
        )
    )
    engine = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    try:
        with TestClient(app_cur) as client:
            tables = set(inspect(engine).get_table_names())
            assert "detection_feedback" in tables

            login = client.post(
                "/api/v1/auth/login",
                json={"email": "legacy@example.com", "password": "StrongPassword1"},
            ).json()
            headers = {"Authorization": f"Bearer {login['tokens']['access_token']}"}

            # Existing scan preserved; add, edit, confirm, reload and verify persistence
            fetched = client.get(f"/api/v1/scans/{scan['id']}", headers=headers)
            assert fetched.status_code == 200

            created = client.post(
                f"/api/v1/scans/{scan['id']}/ingredients",
                headers=headers,
                json={
                    "name": "potato",
                    "bbox": {"x_min": 10, "y_min": 20, "x_max": 120, "y_max": 140},
                    "source": "manual",
                    "is_confirmed": False,
                },
            )
            assert created.status_code == 201
            ing_id = created.json()["id"]

            updated = client.patch(
                f"/api/v1/scans/{scan['id']}/ingredients/{ing_id}",
                headers=headers,
                json={"name": "onion", "is_confirmed": True, "is_uncertain": False},
            )
            assert updated.status_code == 200

            # Duplicate logout must cleanly return 401 (never 503 database error)
            tok = login["tokens"]
            r1 = client.post(
                "/api/v1/auth/logout",
                headers=headers,
                json={"refresh_token": tok["refresh_token"]},
            )
            r2 = client.post(
                "/api/v1/auth/logout",
                headers=headers,
                json={"refresh_token": tok["refresh_token"]},
            )
            assert r1.status_code == 200
            assert r2.status_code == 401

        # Verify duplicate pantry returns clean 409 Conflict (never 503 database error)
        with TestClient(app_cur) as client_p:
            tok_p = client_p.post(
                "/api/v1/auth/login",
                json={"email": "legacy@example.com", "password": "StrongPassword1"},
            ).json()["tokens"]["access_token"]
            hp = {"Authorization": f"Bearer {tok_p}"}
            p1 = client_p.post("/api/v1/pantry", headers=hp, json={"name": "salt"})
            p2 = client_p.post("/api/v1/pantry", headers=hp, json={"name": "salt"})
            assert p1.status_code == 201
            assert p2.status_code == 409

        # New app instance simulates page refresh / backend restart
        app_reload = create_app(
            Settings(
                DATABASE_URL=db_url,
                STORAGE_DIR=tmp_path / "storage",
                SECRET_KEY="resilience-test-secret-key-length-32",
                PRELOAD_AI_MODELS=False,
            )
        )
        with TestClient(app_reload) as client2:
            login2 = client2.post(
                "/api/v1/auth/login",
                json={"email": "legacy@example.com", "password": "StrongPassword1"},
            ).json()
            h2 = {"Authorization": f"Bearer {login2['tokens']['access_token']}"}
            reloaded = client2.get(f"/api/v1/scans/{scan['id']}", headers=h2).json()
            items = {i["id"]: i for i in reloaded["ingredients"]}
            assert items[ing_id]["name"] == "onion"
            assert items[ing_id]["verification_status"] == "User Confirmed"
    finally:
        engine.dispose()
