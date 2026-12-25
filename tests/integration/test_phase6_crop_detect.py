"""Phase 6 integration tests: Crop detection, bbox coordinate translation, and CRUD."""

from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.ai.yolo_detector import (
    BaseIngredientDetector,
    DetectedObject,
    DetectionResult,
)
from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.main import create_app


class _CropAwareDetector(BaseIngredientDetector):
    """Test detector verifying crop coordinates map back accurately to original image space."""

    def __init__(self) -> None:
        self._loaded = True
        self.calls: list[tuple[int, int]] = []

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
        h, w = image_bgr.shape[:2]
        self.calls.append((w, h))
        # First call = full image scan (returns nothing); second call = crop scan (returns apple)
        if len(self.calls) == 1:
            return DetectionResult(detections=[], detection_ms=5.0, model_name="test-crop")
        return DetectionResult(
            detections=[
                DetectedObject(
                    name="apple",
                    raw_label="apple",
                    confidence=0.89,
                    bbox=[10.0 * scale_x, 10.0 * scale_y, 60.0 * scale_x, 60.0 * scale_y],
                    mapping_status="supported",
                    is_uncertain=False,
                )
            ],
            detection_ms=4.2,
            model_name="test-crop",
        )


def _jpeg_bytes(w: int = 800, h: int = 600) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color=(210, 210, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_crop_detect_and_bbox_crud_lifecycle(tmp_path: Path) -> None:
    """Verify crop analysis translates coordinates, persists edits, and enforces bounds & auth."""
    db_path = tmp_path / "phase6.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="phase6-secret-key-at-least-32-chars-ok",
            PRELOAD_AI_MODELS=False,
        )
    )
    app.state.ai_registry.detector = _CropAwareDetector()

    with TestClient(app) as client:
        alice = client.post(
            "/api/v1/auth/register",
            json={
                "email": "alice_crop@example.com",
                "username": "alice_crop",
                "password": "Password123",
            },
        ).json()
        bob = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob_crop@example.com",
                "username": "bob_crop",
                "password": "Password123",
            },
        ).json()

        alice_h = {"Authorization": f"Bearer {alice['tokens']['access_token']}"}
        bob_h = {"Authorization": f"Bearer {bob['tokens']['access_token']}"}

        scan = client.post(
            "/api/v1/scans",
            headers=alice_h,
            files={"file": ("fridge.jpg", _jpeg_bytes(800, 600), "image/jpeg")},
        ).json()
        scan_id = scan["id"]

        # Out-of-bounds crop rejected cleanly with 422
        oob_resp = client.post(
            f"/api/v1/scans/{scan_id}/crop-detect",
            headers=alice_h,
            json={"bbox": {"x_min": 700, "y_min": 500, "x_max": 900, "y_max": 650}},
        )
        assert oob_resp.status_code == 422

        # Cross-user crop attempt rejected with 403
        cross_resp = client.post(
            f"/api/v1/scans/{scan_id}/crop-detect",
            headers=bob_h,
            json={"bbox": {"x_min": 100, "y_min": 100, "x_max": 300, "y_max": 300}},
        )
        assert cross_resp.status_code == 403

        # Valid crop runs OpenCV crop + YOLO crop recognition and persists unconfirmed ingredient
        crop_resp = client.post(
            f"/api/v1/scans/{scan_id}/crop-detect",
            headers=alice_h,
            json={"bbox": {"x_min": 100, "y_min": 120, "x_max": 260, "y_max": 280}},
        )
        assert crop_resp.status_code == 200, crop_resp.text
        crop_data = crop_resp.json()
        assert crop_data["detected"] is True
        assert crop_data["crop_width"] == 160
        assert crop_data["crop_height"] == 160
        assert crop_data["top_detection"]["name"] == "apple"
        # Crop detection translated back into original image coordinates (>= 100, >= 120)
        orig_box = crop_data["top_detection"]["bbox_in_original"]
        assert orig_box[0] >= 100.0 and orig_box[1] >= 120.0
        assert crop_data["updated_ingredient"] is not None
        ing_id = crop_data["updated_ingredient"]["id"]
        assert crop_data["updated_ingredient"]["source"] == "crop"
        assert crop_data["updated_ingredient"]["is_confirmed"] is False

        # Move/resize bounding box and confirm label
        patch_resp = client.patch(
            f"/api/v1/scans/{scan_id}/ingredients/{ing_id}",
            headers=alice_h,
            json={
                "name": "green apple",
                "bbox": {"x_min": 110, "y_min": 130, "x_max": 270, "y_max": 290},
                "is_confirmed": True,
            },
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["name"] == "green apple"
        assert patch_resp.json()["bbox"] == [110.0, 130.0, 270.0, 290.0]
        assert patch_resp.json()["is_confirmed"] is True

        # Add manual box and delete it
        manual_resp = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=alice_h,
            json={
                "name": "paneer",
                "bbox": {"x_min": 320, "y_min": 200, "x_max": 420, "y_max": 300},
                "source": "manual",
                "is_confirmed": True,
            },
        )
        assert manual_resp.status_code == 201
        manual_id = manual_resp.json()["id"]

        del_resp = client.delete(
            f"/api/v1/scans/{scan_id}/ingredients/{manual_id}",
            headers=alice_h,
        )
        assert del_resp.status_code == 200

        # Confirm scan detail reflects final state
        detail = client.get(f"/api/v1/scans/{scan_id}", headers=alice_h).json()
        assert len(detail["ingredients"]) == 1
        assert detail["ingredients"][0]["name"] == "green apple"
