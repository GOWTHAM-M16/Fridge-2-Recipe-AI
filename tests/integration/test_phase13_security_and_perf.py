"""Phase 13 security & performance verification tests."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def _jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(215, 220, 210)).save(buf, format="JPEG")
    return buf.getvalue()


def test_security_headers_cors_sqli_and_upload_hardening(tmp_path: Path) -> None:
    """Verify security headers, timing headers, SQLi resistance, CORS, and upload limits."""
    db_path = tmp_path / "sec.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="phase13-sec-key-at-least-32-chars-long!",
            CORS_ORIGINS="http://localhost:5173",
            MAX_UPLOAD_SIZE_MB=1,
            PRELOAD_AI_MODELS=False,
        )
    )

    with TestClient(app) as client:
        # 1. Timing & defensive headers on responses
        health_resp = client.get("/api/v1/health", headers={"Origin": "https://evil.example.com"})
        assert health_resp.status_code == 200
        assert "X-Response-Time-Ms" in health_resp.headers
        assert float(health_resp.headers["X-Response-Time-Ms"]) >= 0.0
        assert health_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert health_resp.headers["X-Frame-Options"] == "DENY"
        # Disallowed origin must not receive CORS allow header
        assert "access-control-allow-origin" not in health_resp.headers

        # Trusted origin receives CORS allow header
        cors_ok = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # 2. Register two users and verify Cache-Control: no-store on auth routes
        alice_reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice_sec@example.com",
                "username": "alice_sec",
                "password": "Password123",
            },
        )
        assert alice_reg.headers.get("Cache-Control") == "no-store"
        alice = alice_reg.json()
        bob = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob_sec@example.com",
                "username": "bob_sec",
                "password": "Password123",
            },
        ).json()

        alice_h = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}
        bob_h = {"Authorization": f"Bearer {bob['tokens']['access_token']}"}

        # 3. SQL injection payload in recipe filter query does not affect recipes table
        sqli_resp = client.get(
            "/api/v1/recipes",
            params={"q": "'; DROP TABLE recipes; --"},
        )
        assert sqli_resp.status_code == 200
        assert sqli_resp.json()["items"] == []
        assert client.get("/api/v1/recipes").json()["total"] >= 100

        # 4. Reject SVG XSS upload disguised as JPEG and oversized (>1MB) payload
        svg_xss = client.post(
            "/api/v1/scans",
            headers=alice_h,
            files={"file": ("attack.jpg", b"<svg onload=alert(1)></svg>", "image/jpeg")},
        )
        assert svg_xss.status_code == 422

        oversized = client.post(
            "/api/v1/scans",
            headers=alice_h,
            files={"file": ("huge.jpg", b"\xff\xd8\xff" + (b"\x00" * (1024 * 1024 + 50)), "image/jpeg")},
        )
        assert oversized.status_code == 422

        # 5. Cross-user authorization check across scan, ingredient, and inventory endpoints
        scan = client.post(
            "/api/v1/scans",
            headers=alice_h,
            files={"file": ("fridge.jpg", _jpeg_bytes(), "image/jpeg")},
        ).json()
        scan_id = scan["id"]
        ing = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=alice_h,
            json={"name": "tomato", "is_confirmed": False},
        ).json()

        assert client.get(f"/api/v1/scans/{scan_id}/inventory", headers=bob_h).status_code == 403
        assert client.post(f"/api/v1/scans/{scan_id}/confirm", headers=bob_h).status_code == 403
        assert (
            client.patch(
                f"/api/v1/scans/{scan_id}/ingredients/{ing['id']}",
                headers=bob_h,
                json={"name": "hacked"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/scans/{scan_id}/ingredients/{ing['id']}",
                headers=bob_h,
            ).status_code
            == 403
        )

        # 6. Model readiness endpoint reports without secrets
        models_resp = client.get("/api/v1/health/models")
        assert models_resp.status_code == 200
        assert models_resp.json()["recipes_seeded"] >= 100


def test_frontend_bundle_contains_no_backend_secrets() -> None:
    """Verify frontend source files never embed SECRET_KEY or password hashes."""
    frontend_src = PROJECT_ROOT / "frontend" / "src"
    for path in frontend_src.rglob("*.js*"):
        text = path.read_text(encoding="utf-8")
        assert "SECRET_KEY" not in text
        assert "GEMINI_API_KEY" not in text
        assert "hashed_password" not in text
        assert "$argon2id$" not in text
