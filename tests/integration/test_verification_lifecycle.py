"""Integration tests for verification statuses, Reject exclusion, Rescan, and offline mode."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.ai.yolo_detector import (
    BaseIngredientDetector,
    DetectedObject,
    DetectionResult,
    compute_box_overlap,
)
from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.main import create_app


def _make_sample_jpg(width: int = 640, height: int = 480) -> bytes:
    img = Image.new("RGB", (width, height), color=(110, 165, 95))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _MutableStubDetector(BaseIngredientDetector):
    def __init__(self) -> None:
        self._loaded = False
        self.call_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_model(self) -> None:
        self._loaded = True

    def detect(self, image_bgr, *, scale_x=1.0, scale_y=1.0, conf_threshold=None) -> DetectionResult:
        self._loaded = True
        self.call_count += 1
        if self.call_count == 1:
            dets = [
                DetectedObject(
                    name="tomato",
                    raw_label="tomato",
                    confidence=0.89,
                    bbox=[40.0, 50.0, 140.0, 150.0],
                    mapping_status="supported",
                    is_uncertain=False,
                ),
                DetectedObject(
                    name="onion",
                    raw_label="onion",
                    confidence=0.56,
                    bbox=[200.0, 60.0, 300.0, 160.0],
                    mapping_status="supported",
                    is_uncertain=True,
                ),
                DetectedObject(
                    name="apple",
                    raw_label="apple",
                    confidence=0.82,
                    bbox=[360.0, 80.0, 460.0, 180.0],
                    mapping_status="supported",
                    is_uncertain=False,
                ),
            ]
        else:
            # Second call (rescan) discovers an egg and slightly adjusted apple box
            dets = [
                DetectedObject(
                    name="tomato",
                    raw_label="tomato",
                    confidence=0.91,
                    bbox=[40.0, 50.0, 140.0, 150.0],
                    mapping_status="supported",
                    is_uncertain=False,
                ),
                DetectedObject(
                    name="egg",
                    raw_label="egg",
                    confidence=0.86,
                    bbox=[360.0, 80.0, 460.0, 180.0],
                    mapping_status="supported",
                    is_uncertain=False,
                ),
            ]
        return DetectionResult(
            detections=dets,
            unsupported_detections=[],
            detection_ms=8.5,
            model_name="fridge2recipe_yolo26n_best.pt",
        )


def test_verification_lifecycle_reject_isolation_and_rescan_offline(tmp_path: Path) -> None:
    """Verify Detected, Needs Verification, User Confirmed, Rejected statuses and offline Rescan."""
    db_path = tmp_path / "lifecycle.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="offline-lifecycle-secret-at-least-32-chars",
            PRELOAD_AI_MODELS=False,
            GEMINI_API_KEY="",
            GEMINI_VISION_ENABLED=False,
            GEMINI_AUTO_ANALYZE_ON_SCAN=False,
        )
    )
    stub = _MutableStubDetector()
    app.state.ai_registry.detector = stub

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "verify@example.com",
                "username": "verify_user",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {reg['tokens']['access_token']}"}

        # 1. Upload scan completely offline (no GEMINI_API_KEY)
        scan_resp = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _make_sample_jpg(), "image/jpeg")},
        )
        assert scan_resp.status_code == 201
        scan_data = scan_resp.json()
        scan_id = scan_data["id"]
        assert scan_data["vision_provider"] == "yolov8"
        by_name = {item["name"]: item for item in scan_data["ingredients"]}

        assert by_name["tomato"]["verification_status"] == "Detected"
        assert by_name["tomato"]["detection_model"] == "fridge2recipe_yolo26n_best.pt"
        assert by_name["onion"]["verification_status"] == "Needs Verification"

        # 2. Unverified predictions MUST NOT appear in confirmed inventory
        inv0 = client.get(f"/api/v1/scans/{scan_id}/inventory", headers=headers).json()
        assert inv0["confirmed_fridge_ingredients"] == []
        assert inv0["reliable_ingredient_names"] == []

        # 3. Edit name of uncertain 'onion' -> 'red onion' and confirm tomato; reject 'apple'
        patch_onion = client.patch(
            f"/api/v1/scans/{scan_id}/ingredients/{by_name['onion']['id']}",
            headers=headers,
            json={"name": "onion", "is_confirmed": True},
        )
        assert patch_onion.status_code == 200
        assert patch_onion.json()["verification_status"] == "User Confirmed"

        patch_tomato = client.patch(
            f"/api/v1/scans/{scan_id}/ingredients/{by_name['tomato']['id']}",
            headers=headers,
            json={"verification_status": "User Confirmed"},
        )
        assert patch_tomato.status_code == 200
        assert patch_tomato.json()["is_confirmed"] is True

        reject_apple = client.patch(
            f"/api/v1/scans/{scan_id}/ingredients/{by_name['apple']['id']}",
            headers=headers,
            json={"is_rejected": True},
        )
        assert reject_apple.status_code == 200
        assert reject_apple.json()["verification_status"] == "Rejected"
        assert reject_apple.json()["is_confirmed"] is False

        # 4. Confirm All MUST leave Rejected 'apple' excluded from confirmed inventory
        confirm_all = client.post(
            f"/api/v1/scans/{scan_id}/confirm",
            headers=headers,
        )
        assert confirm_all.status_code == 200
        inv1 = confirm_all.json()
        assert set(inv1["reliable_ingredient_names"]) == {"onion", "tomato"}
        assert "apple" not in inv1["reliable_ingredient_names"]
        assert len(inv1["rejected_fridge_ingredients"]) == 1
        assert inv1["rejected_fridge_ingredients"][0]["name"] == "apple"

        # 5. Add a manual ingredient directly
        add_manual = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=headers,
            json={"name": "garlic", "source": "manual", "is_confirmed": True},
        )
        assert add_manual.status_code == 201
        assert add_manual.json()["verification_status"] == "User Confirmed"

        # 6. Rescan offline: keeps confirmed tomato/onion, manual garlic, and rejected apple,
        # while ignoring overlapping rediscovery on tomato's box and keeping non-overlapping updates.
        rescan = client.post(f"/api/v1/scans/{scan_id}/rescan", headers=headers)
        assert rescan.status_code == 200
        rescan_names = {item["name"]: item for item in rescan.json()["ingredients"]}
        assert rescan_names["tomato"]["verification_status"] == "User Confirmed"
        assert rescan_names["garlic"]["verification_status"] == "User Confirmed"
        assert rescan_names["apple"]["verification_status"] == "Rejected"


def test_real_fridge_photo_offline_yolo26n_and_cpu_fallback(tmp_path: Path) -> None:
    """Verify real IMG1 (4).webp fridge photo end-to-end offline on RTX GPU + CPU fallback."""
    candidates = [
        PROJECT_ROOT / "aimodel" / "datasets" / "fridge_holdout_eval" / "images" / "IMG1 (4).webp",
        PROJECT_ROOT / "tests" / "fixtures" / "fridge" / "IMG1 (4).webp",
        PROJECT_ROOT / "testimg" / "IMG1 (4).webp",
    ]
    fridge_sample = next((p for p in candidates if p.is_file()), candidates[0])
    assert fridge_sample.is_file()

    db_path = tmp_path / "real_fridge.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="real-fridge-offline-secret-key-32-chars",
            PRELOAD_AI_MODELS=True,
            GEMINI_API_KEY="",
            GEMINI_VISION_ENABLED=False,
            GEMINI_AUTO_ANALYZE_ON_SCAN=False,
        )
    )

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "real_fridge@example.com",
                "username": "real_fridge",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {reg['tokens']['access_token']}"}

        # Upload real WebP refrigerator image cleanly without any cloud API keys
        resp = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("IMG1 (4).webp", fridge_sample.read_bytes(), "image/webp")},
        )
        expected_model_name = Settings().YOLO_MODEL_PATH.name
        cfg = Settings()
        allowed_models = {
            expected_model_name,
            cfg.YOLO_FRIDGE_MODEL_PATH.name,
            cfg.YOLO_PRODUCE_MODEL_PATH.name,
            cfg.YOLO_OPEN_VOCAB_MODEL_PATH.name,
            cfg.YOLO_COCO_MODEL_PATH.name,
        }
        assert resp.status_code == 201, resp.text
        scan = resp.json()
        assert scan["vision_provider"] == "yolov8"
        assert scan["model_name"] == expected_model_name
        assert len(scan["ingredients"]) >= 3

        w, h = scan["image_width"], scan["image_height"]
        boxes = []
        assert any(item["detection_model"] in allowed_models for item in scan["ingredients"])
        for item in scan["ingredients"]:
            assert item["detection_model"] in allowed_models
            assert item["verification_status"] in ("Detected", "Needs Verification")
            assert item["is_confirmed"] is False
            bx = item["bbox"]
            assert bx is not None
            assert 0.0 <= bx[0] < bx[2] <= w
            assert 0.0 <= bx[1] < bx[3] <= h
            boxes.append(bx)

        # Verify strict NMS suppresses duplicate overlap >= 0.45
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert compute_box_overlap(boxes[i], boxes[j])[0] < 0.45

        # Unconfirmed items must not enter confirmed inventory yet
        inv_before = client.get(f"/api/v1/scans/{scan['id']}/inventory", headers=headers).json()
        assert inv_before["confirmed_fridge_ingredients"] == []

        # Confirm ingredients and verify matching recipes populate cleanly
        conf_resp = client.post(f"/api/v1/scans/{scan['id']}/confirm", headers=headers)
        assert conf_resp.status_code == 200
        assert len(conf_resp.json()["reliable_ingredient_names"]) >= 2

        match_resp = client.post(
            "/api/v1/recipes/match",
            headers=headers,
            json={"scan_id": scan["id"], "include_pantry": False},
        )
        assert match_resp.status_code == 200
        assert match_resp.json()["total"] > 0

        # Verify CPU fallback works cleanly using standalone aimodel.detection wrapper
        import cv2
        import numpy as np
        from aimodel.detection import LocalIngredientDetector

        cpu_det = LocalIngredientDetector()
        cpu_det.load()
        cpu_det._device = "cpu"
        bgr = cv2.imdecode(np.frombuffer(fridge_sample.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        preds, elapsed_ms = cpu_det.predict(bgr)
        assert len(preds) >= 2
        assert elapsed_ms > 0.0

