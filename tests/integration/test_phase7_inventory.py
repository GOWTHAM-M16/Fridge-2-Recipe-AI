"""Phase 7 integration tests: Ingredient confirmation and separate pantry staples."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def _jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(200, 210, 190)).save(buf, format="JPEG")
    return buf.getvalue()


def test_confirmed_inventory_vs_pending_and_separate_pantry_staples(tmp_path: Path) -> None:
    """Verify unconfirmed detections stay unreliable and pantry staples stay separated."""
    db_path = tmp_path / "phase7.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="phase7-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        alice = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice_inv@example.com",
                "username": "alice_inv",
                "password": "Password123",
            },
        ).json()
        bob = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob_inv@example.com",
                "username": "bob_inv",
                "password": "Password123",
            },
        ).json()

        alice_h = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}
        bob_h = {"Authorization": f"Bearer {bob['tokens']['access_token']}"}

        scan = client.post(
            "/api/v1/scans",
            headers=alice_h,
            files={"file": ("fridge.jpg", _jpeg_bytes(), "image/jpeg")},
        ).json()
        scan_id = scan["id"]

        # Add unconfirmed detection and confirmed manual ingredient
        pending_item = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=alice_h,
            json={"name": "cucumber", "is_confirmed": False, "source": "yolo", "confidence": 0.65},
        ).json()
        confirmed_item = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=alice_h,
            json={
                "name": "tomato",
                "is_confirmed": True,
                "source": "manual",
                "quantity": 3,
                "unit": "pcs",
            },
        ).json()

        # Add separate pantry staples (salt available, butter unavailable)
        salt = client.post(
            "/api/v1/pantry",
            headers=alice_h,
            json={"name": "salt", "is_available": True},
        )
        assert salt.status_code == 201
        butter = client.post(
            "/api/v1/pantry",
            headers=alice_h,
            json={"name": "butter", "is_available": False},
        ).json()

        # Duplicate pantry item rejected with 409
        assert (
            client.post(
                "/api/v1/pantry",
                headers=alice_h,
                json={"name": "SALT"},
            ).status_code
            == 409
        )

        # Unconfirmed item MUST NOT appear in reliable_ingredient_names
        inv_before = client.get(
            f"/api/v1/scans/{scan_id}/inventory",
            headers=alice_h,
        ).json()
        assert len(inv_before["confirmed_fridge_ingredients"]) == 1
        assert len(inv_before["pending_fridge_ingredients"]) == 1
        assert inv_before["reliable_ingredient_names"] == ["tomato", "salt"]

        # Confirm the pending item
        confirm_resp = client.post(
            f"/api/v1/scans/{scan_id}/confirm",
            headers=alice_h,
            json={"ingredient_ids": [pending_item["id"]]},
        )
        assert confirm_resp.status_code == 200
        inv_after = confirm_resp.json()
        assert len(inv_after["confirmed_fridge_ingredients"]) == 2
        assert len(inv_after["pending_fridge_ingredients"]) == 0
        assert set(inv_after["reliable_ingredient_names"]) == {"tomato", "cucumber", "salt"}

        # Cross-user pantry access blocked with 403
        assert (
            client.patch(
                f"/api/v1/pantry/{butter['id']}",
                headers=bob_h,
                json={"is_available": True},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/pantry/{butter['id']}",
                headers=bob_h,
            ).status_code
            == 403
        )

        assert confirmed_item["quantity"] == 3.0
