"""Phase 5 integration tests: Scan upload, real YOLOv8 pipeline, model swap, and ownership."""

from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.ai.yolo_detector import (
    BaseIngredientDetector,
    DetectedObject,
    DetectionResult,
    UnsupportedDetectionSummary,
)
from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app


class _FineTunedStubAdapter(BaseIngredientDetector):
    """Test adapter verifying BaseIngredientDetector swap capability for fine-tuned models."""

    def __init__(self) -> None:
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_model(self) -> None:
        self._loaded = True

    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        conf_threshold: float | None = None,
    ) -> DetectionResult:
        return DetectionResult(
            detections=[
                DetectedObject(
                    name="tomato",
                    raw_label="tomato",
                    confidence=0.93,
                    bbox=[40.0 * scale_x, 50.0 * scale_y, 140.0 * scale_x, 160.0 * scale_y],
                    mapping_status="supported",
                    is_uncertain=False,
                ),
                DetectedObject(
                    name="bottled item (verify label)",
                    raw_label="bottle",
                    confidence=0.61,
                    bbox=[200.0 * scale_x, 30.0 * scale_y, 260.0 * scale_x, 220.0 * scale_y],
                    mapping_status="uncertain",
                    is_uncertain=True,
                ),
            ],
            unsupported_detections=[
                UnsupportedDetectionSummary(
                    raw_label="vase",
                    confidence=0.45,
                    reason="Class is not in configured food ingredient mapping.",
                )
            ],
            detection_ms=12.4,
            model_name="custom-food-yolov8.pt",
        )


def _create_jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    img = Image.new("RGB", (width, height), color=(220, 230, 215))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_scan_upload_real_yolov8_and_per_user_access_control(tmp_path: Path) -> None:
    """Verify real YOLOv8 startup load, image upload, secure serving, and cross-user isolation."""
    db_path = tmp_path / "scans.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="scan-test-secret-key-at-least-32-chars",
            PRELOAD_AI_MODELS=True,
        )
    )

    with TestClient(app) as client:
        assert app.state.ai_registry.detector.is_loaded is True

        alice = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice_scan@example.com",
                "username": "alice_scan",
                "password": "Password123",
            },
        ).json()
        bob = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob_scan@example.com",
                "username": "bob_scan",
                "password": "Password123",
            },
        ).json()

        alice_headers = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}
        bob_headers = {"Authorization": f"Bearer {bob['tokens']['access_token']}"}

        # Unauthenticated upload rejected
        unauth = client.post(
            "/api/v1/scans",
            files={"file": ("fridge.jpg", _create_jpeg_bytes(), "image/jpeg")},
        )
        assert unauth.status_code == 401

        # Invalid content rejected cleanly
        bad_file = client.post(
            "/api/v1/scans",
            headers=alice_headers,
            files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad_file.status_code == 422

        # Real upload runs OpenCV + real YOLOv8 inference
        upload_resp = client.post(
            "/api/v1/scans",
            headers=alice_headers,
            files={"file": ("my_fridge_secret_name.jpg", _create_jpeg_bytes(), "image/jpeg")},
        )
        assert upload_resp.status_code == 201, upload_resp.text
        scan = upload_resp.json()
        assert scan["image_filename"] != "my_fridge_secret_name.jpg"
        assert scan["image_format"] == "JPEG"
        assert scan["image_width"] == 640
        assert scan["image_height"] == 480
        assert scan["preprocessing_ms"] >= 0.0
        assert scan["detection_ms"] >= 0.0
        assert scan["total_ms"] >= 0.0
        assert scan["model_name"] == Settings().YOLO_MODEL_PATH.name
        assert scan["ingredients"] == []

        # Owner can read scan & image; another user gets 403 Forbidden
        assert client.get(f"/api/v1/scans/{scan['id']}", headers=alice_headers).status_code == 200
        img_resp = client.get(f"/api/v1/scans/{scan['id']}/image", headers=alice_headers)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/jpeg")

        assert client.get(f"/api/v1/scans/{scan['id']}", headers=bob_headers).status_code == 403
        assert (
            client.get(f"/api/v1/scans/{scan['id']}/image", headers=bob_headers).status_code
            == 403
        )


def test_swappable_detector_persists_multi_ingredient_bboxes(tmp_path: Path) -> None:
    """Verify swappable BaseIngredientDetector adapter persists multi-box coordinates."""
    db_path = tmp_path / "swap.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="swap-test-secret-key-at-least-32-chars",
            PRELOAD_AI_MODELS=False,
            GEMINI_API_KEY="",
        )
    )
    app.state.ai_registry.detector = _FineTunedStubAdapter()

    with TestClient(app) as client:
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "swap@example.com",
                "username": "swap_user",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}

        resp = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.png", _create_jpeg_bytes(800, 600), "image/jpeg")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["model_name"] == "custom-food-yolov8.pt"
        assert len(data["ingredients"]) == 2
        assert data["ingredients"][0]["name"] == "tomato"
        assert data["ingredients"][0]["bbox"] == [40.0, 50.0, 140.0, 160.0]
        assert data["ingredients"][0]["is_uncertain"] is False
        assert data["ingredients"][1]["is_uncertain"] is True
        assert len(data["unsupported_detections"]) == 1
        assert data["unsupported_detections"][0]["raw_label"] == "vase"

        from app.ai.gemini_verifier import (
            GeminiMissedIngredient,
            GeminiScanAnalysis,
            GeminiVerifiedBox,
        )

        class _StubGeminiVerifier:
            is_configured = True
            primary_model_name = "stub-gemini-vision"

            async def analyze_scan_image(self, **kwargs) -> GeminiScanAnalysis:
                verified_map = {
                    idx: GeminiVerifiedBox(
                        box_index=idx,
                        is_food=True,
                        ingredient_name="orange juice",
                        raw_name="Orange juice",
                        confidence=0.84,
                        needs_verification=False,
                    )
                    for idx, _ in kwargs.get("uncertain_boxes", [])
                }
                return GeminiScanAnalysis(
                    available=True,
                    model_name="stub-gemini-vision",
                    analysis_ms=11.2,
                    verified_uncertain=verified_map,
                    missed_ingredients=[
                        GeminiMissedIngredient(
                            name="lettuce",
                            raw_name="lettuce",
                            confidence=0.91,
                            needs_verification=False,
                            bbox=[280.0, 260.0, 420.0, 440.0],
                        )
                    ],
                )

        app.state.ai_registry.gemini = _StubGeminiVerifier()
        verify_resp = client.post(
            f"/api/v1/scans/{data['id']}/verify-uncertain",
            headers=headers,
        )
        assert verify_resp.status_code == 200
        verify_payload = verify_resp.json()
        assert verify_payload["vlm_available"] is True
        assert verify_payload["missed_added_count"] == 1

        refreshed_resp = client.get(f"/api/v1/scans/{data['id']}", headers=headers)
        assert refreshed_resp.status_code == 200
        refreshed = refreshed_resp.json()
        names = [item["name"] for item in refreshed["ingredients"]]
        assert "orange juice" in names
        assert "lettuce" in names
        assert all(item["is_confirmed"] is False for item in refreshed["ingredients"])


def test_auto_gemini_verification_fixes_high_conf_mislabel_and_drops_non_food(
    tmp_path: Path,
) -> None:
    """Verify auto scan verification fixes high-conf misclassifications and drops noise."""
    db_path = tmp_path / "auto_gemini.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="auto-gemini-secret-key-at-least-32-chars",
            PRELOAD_AI_MODELS=False,
            GEMINI_API_KEY="stub-test-key",
            GEMINI_VISION_ENABLED=True,
            GEMINI_AUTO_ANALYZE_ON_SCAN=True,
        )
    )
    app.state.ai_registry.detector = _FineTunedStubAdapter()

    from app.ai.gemini_verifier import (
        GeminiMissedIngredient,
        GeminiScanAnalysis,
        GeminiVerifiedBox,
    )

    class _CorrectingGeminiStub:
        is_configured = True
        primary_model_name = "stub-gemini-3.1-flash-lite"

        async def analyze_scan_image(self, **kwargs) -> GeminiScanAnalysis:
            boxes = kwargs.get("uncertain_boxes", [])
            # Verify BOTH high-confidence (idx=0) and uncertain (idx=1) boxes were sent.
            assert len(boxes) == 2
            return GeminiScanAnalysis(
                available=True,
                model_name="stub-gemini-3.1-flash-lite",
                analysis_ms=14.0,
                verified_uncertain={
                    0: GeminiVerifiedBox(
                        box_index=0,
                        is_food=True,
                        ingredient_name="red bell pepper",
                        raw_name="red bell pepper",
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    1: GeminiVerifiedBox(
                        box_index=1,
                        is_food=False,
                        ingredient_name=None,
                        raw_name="plastic tray",
                        confidence=0.92,
                        needs_verification=False,
                    ),
                },
                missed_ingredients=[
                    GeminiMissedIngredient(
                        name="eggplant",
                        raw_name="eggplant",
                        confidence=0.95,
                        needs_verification=False,
                        bbox=[310.0, 90.0, 440.0, 290.0],
                    )
                ],
            )

    app.state.ai_registry.gemini = _CorrectingGeminiStub()

    with TestClient(app) as client:
        user = client.post(
            "/api/v1/auth/register",
            json={
                "email": "gemini_fix@example.com",
                "username": "gemini_fix",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {user['tokens']['access_token']}"}
        resp = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _create_jpeg_bytes(800, 600), "image/jpeg")},
        )
        assert resp.status_code == 201, resp.text
        payload = resp.json()
        assert payload["vision_provider"] == "yolov8+gemini"
        by_name = {item["name"]: item for item in payload["ingredients"]}
        assert "tomato" not in by_name
        assert "bottled item (verify label)" not in by_name
        assert by_name["red bell pepper"]["bbox"] == [40.0, 50.0, 140.0, 160.0]
        assert by_name["eggplant"]["bbox"] == [310.0, 90.0, 440.0, 290.0]
