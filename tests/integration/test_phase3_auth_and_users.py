"""Phase 3 integration tests: Auth flows, JWT revocation, authorization, and rate limits."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app
from app.models import FridgeScan, Recipe, RecipeRating, User


def _build_test_app(tmp_path: Path, *, auth_rate_limit: int = 20):
    db_path = tmp_path / "auth_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)
    settings = Settings(
        DATABASE_URL=db_url,
        SECRET_KEY="test-secret-key-at-least-32-chars-long!",
        AUTH_RATE_LIMIT_PER_MINUTE=auth_rate_limit,
        PRELOAD_AI_MODELS=False,
    )
    return create_app(settings)


def _register_user(
    client: TestClient,
    *,
    email: str,
    username: str,
    password: str = "SecurePass123",
    full_name: str = "Test Chef",
) -> dict:
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "password": password,
            "full_name": full_name,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_register_login_and_argon2id_storage(tmp_path: Path) -> None:
    """Verify registration hashes passwords with Argon2id and enforces unique accounts."""
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        reg_data = _register_user(client, email="alice@example.com", username="alice_chef")
        assert reg_data["user"]["email"] == "alice@example.com"
        assert "hashed_password" not in reg_data["user"]
        assert reg_data["tokens"]["token_type"] == "bearer"

        # Verify database stores Argon2id hash, never plaintext
        with app.state.session_factory() as session:
            user = session.query(User).filter(User.email == "alice@example.com").one()
            assert user.hashed_password.startswith("$argon2id$")
            assert user.hashed_password != "SecurePass123"

        # Duplicate email or username returns 409 Conflict
        dup_email = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice@example.com",
                "username": "alice_two",
                "password": "SecurePass123",
            },
        )
        assert dup_email.status_code == 409

        dup_user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice2@example.com",
                "username": "alice_chef",
                "password": "SecurePass123",
            },
        )
        assert dup_user.status_code == 409

        # Valid login succeeds
        login_ok = client.post(
            "/api/v1/auth/login",
            json={"email": "ALICE@EXAMPLE.COM", "password": "SecurePass123"},
        )
        assert login_ok.status_code == 200
        assert login_ok.json()["user"]["username"] == "alice_chef"

        # Invalid password or unknown email gives identical safe 401 message
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "WrongPassword9"},
        )
        bad_email = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "SecurePass123"},
        )
        assert bad_pw.status_code == 401
        assert bad_email.status_code == 401
        assert bad_pw.json()["error"]["message"] == bad_email.json()["error"]["message"]


def test_protected_profile_update_and_password_change(tmp_path: Path) -> None:
    """Verify JWT protection, profile preference updates, and password rotation."""
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated access is rejected
        assert client.get("/api/v1/users/me").status_code == 401

        reg_data = _register_user(client, email="bob@example.com", username="bob_cook")
        access = reg_data["tokens"]["access_token"]
        headers = {"Authorization": f"Bearer {access}"}

        me_resp = client.get("/api/v1/users/me", headers=headers)
        assert me_resp.status_code == 200
        assert me_resp.json()["username"] == "bob_cook"

        patch_resp = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={
                "full_name": "Chef Bob",
                "dietary_preferences": ["vegetarian", "gluten-free", "vegetarian"],
                "preferred_categories": ["Indian", "Quick Meals"],
                "preferred_prep_time_minutes": 25,
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["full_name"] == "Chef Bob"
        assert updated["dietary_preferences"] == ["vegetarian", "gluten-free"]
        assert updated["preferred_categories"] == ["Indian", "Quick Meals"]
        assert updated["preferred_prep_time_minutes"] == 25

        # Invalid dietary tag fails schema validation
        invalid_diet = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"dietary_preferences": ["unsupported-diet"]},
        )
        assert invalid_diet.status_code == 422

        # Wrong current password rejected
        bad_pw_change = client.post(
            "/api/v1/users/me/password",
            headers=headers,
            json={"current_password": "WrongPassword1", "new_password": "NewSecure999"},
        )
        assert bad_pw_change.status_code == 401

        # Valid password change succeeds and invalidates old password on login
        ok_pw_change = client.post(
            "/api/v1/users/me/password",
            headers=headers,
            json={"current_password": "SecurePass123", "new_password": "NewSecure999"},
        )
        assert ok_pw_change.status_code == 200

        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "bob@example.com", "password": "SecurePass123"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "bob@example.com", "password": "NewSecure999"},
            ).status_code
            == 200
        )


def test_refresh_rotation_and_secure_logout_revocation(tmp_path: Path) -> None:
    """Verify refresh token rotation blocks replay and logout revokes both tokens."""
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        alice = _register_user(client, email="a@example.com", username="user_a")
        bob = _register_user(client, email="b@example.com", username="user_b")

        old_refresh = alice["tokens"]["refresh_token"]
        refresh_resp = client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": old_refresh},
        )
        assert refresh_resp.status_code == 200
        new_tokens = refresh_resp.json()

        # Replaying rotated refresh token must fail
        replay_resp = client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": old_refresh},
        )
        assert replay_resp.status_code == 401

        # Cross-user token revocation attempt must fail with 403
        cross_logout = client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {alice['tokens']['access_token']}"},
            json={"refresh_token": bob["tokens"]["refresh_token"]},
        )
        assert cross_logout.status_code == 403

        # Logout revokes active access token and refresh token
        logout_resp = client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
            json={"refresh_token": new_tokens["refresh_token"]},
        )
        assert logout_resp.status_code == 200

        assert (
            client.get(
                "/api/v1/users/me",
                headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/auth/refresh",
                json={"refresh_token": new_tokens["refresh_token"]},
            ).status_code
            == 401
        )


def test_per_user_resource_isolation_for_scans_and_ratings(tmp_path: Path) -> None:
    """Verify users can only read their own scans and recipe ratings."""
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        alice = _register_user(client, email="alice_iso@example.com", username="alice_iso")
        bob = _register_user(client, email="bob_iso@example.com", username="bob_iso")

        with app.state.session_factory() as session:
            recipe = Recipe(
                id="rec_iso_1",
                name="Dal Tadka",
                description="Yellow lentil curry",
                category="Dinner",
                cuisine="Indian",
                ingredients=[{"name": "lentils", "quantity": 1, "unit": "cup"}],
                prep_time_minutes=10,
                cook_time_minutes=20,
                difficulty="easy",
                instructions=["Boil lentils", "Add tempering"],
                nutrition=None,
                dietary_tags=["vegetarian", "vegan"],
            )
            session.add(recipe)
            session.flush()

            alice_scan = FridgeScan(
                user_id=alice["user"]["id"],
                image_filename="alice_scan.jpg",
                image_width=640,
                image_height=480,
                image_format="JPEG",
            )
            bob_scan = FridgeScan(
                user_id=bob["user"]["id"],
                image_filename="bob_scan.jpg",
                image_width=800,
                image_height=600,
                image_format="JPEG",
            )
            session.add_all([alice_scan, bob_scan])
            session.flush()

            alice_rating = RecipeRating(
                user_id=alice["user"]["id"],
                recipe_id=recipe.id,
                rating=5,
                review_text="Loved it",
            )
            bob_rating = RecipeRating(
                user_id=bob["user"]["id"],
                recipe_id=recipe.id,
                rating=2,
                review_text="Too spicy",
            )
            session.add_all([alice_rating, bob_rating])
            session.commit()
            bob_scan_id = bob_scan.id
            alice_scan_id = alice_scan.id

        alice_headers = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}

        scans_resp = client.get("/api/v1/users/me/scans", headers=alice_headers)
        assert scans_resp.status_code == 200
        assert scans_resp.json()["total"] == 1
        assert scans_resp.json()["items"][0]["id"] == alice_scan_id

        # Accessing Bob's private scan must fail with 403 Forbidden
        forbidden_scan = client.get(
            f"/api/v1/users/me/scans/{bob_scan_id}",
            headers=alice_headers,
        )
        assert forbidden_scan.status_code == 403

        ratings_resp = client.get("/api/v1/users/me/ratings", headers=alice_headers)
        assert ratings_resp.status_code == 200
        assert ratings_resp.json()["total"] == 1
        assert ratings_resp.json()["items"][0]["rating"] == 5


def test_auth_rate_limiting_blocks_excessive_attempts(tmp_path: Path) -> None:
    """Verify auth endpoints enforce per-IP rate limiting with HTTP 429."""
    app = _build_test_app(tmp_path, auth_rate_limit=3)
    with TestClient(app) as client:
        for _ in range(3):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@example.com", "password": "Password123"},
            )
            assert resp.status_code == 401

        limited = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "Password123"},
        )
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"
