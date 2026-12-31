"""Unit & end-to-end verification tests for comprehensive food vocabulary, unknown-food guard, and local VLM crop verification."""

from pathlib import Path

import cv2
import torch
from app.ai.local_vlm import LocalVLMVerifier
from app.ai.yolo_detector import ClassMappingConfig
from app.core.config import PROJECT_ROOT, Settings
from app.db.init_db import upgrade_database
from app.db.session import create_session_factory, create_sqlalchemy_engine
from app.main import create_app
from app.models.scan import DetectedIngredient, FridgeScan
from app.models.user import User
from app.services.inventory_service import InventoryService
from app.services.matching_service import normalize_ingredient_name
from fastapi.testclient import TestClient


def test_unknown_food_class_mapping_and_inventory_confirmation_guard(tmp_path: Path) -> None:
    """Verify 'unknown food' stays uncertain and can NEVER enter confirmed recipe inventory."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")
    name, status, uncertain = mapping.map_label(
        raw_label="unknown food",
        confidence=0.32,
        default_threshold=0.25,
    )
    assert name == "Unknown / Unrecognized Food"
    assert status == "uncertain"
    assert uncertain is True

    db_path = tmp_path / "unknown_guard.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = Settings(DATABASE_URL=db_url)
    upgrade_database("head", database_url=db_url)
    engine = create_sqlalchemy_engine(cfg)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as session:
            user = User(
                email="unk@example.com",
                username="unk_tester",
                hashed_password="x",
                dietary_preferences=[],
                preferred_categories=[],
            )
            session.add(user)
            session.flush()

            scan = FridgeScan(
                user_id=user.id,
                image_filename="test.jpg",
                image_width=640,
                image_height=480,
                image_format="JPEG",
                preprocessing_ms=1.0,
                detection_ms=2.0,
                status="completed",
            )
            session.add(scan)
            session.flush()

            tomato_row = DetectedIngredient(
                scan_id=scan.id,
                name="tomato",
                raw_label="tomato",
                confidence=0.91,
                is_confirmed=False,
                is_uncertain=False,
                is_rejected=False,
            )
            unknown_row = DetectedIngredient(
                scan_id=scan.id,
                name="Unknown / Unrecognized Food",
                raw_label="Unknown / Unrecognized Food (uncertain bowl)",
                confidence=0.31,
                is_confirmed=False,
                is_uncertain=True,
                is_rejected=False,
            )
            session.add_all([tomato_row, unknown_row])
            session.commit()

            svc = InventoryService(session)
            svc.confirm_scan_ingredients(
                user=user,
                scan_id=scan.id,
                ingredient_ids=[unknown_row.id],
            )
            inv = svc.confirm_scan_ingredients(
                user=user,
                scan_id=scan.id,
            )
            assert "tomato" in inv.reliable_ingredient_names
            assert all("unknown" not in item.lower() for item in inv.reliable_ingredient_names)
            unk_rows = [r for r in inv.pending_fridge_ingredients if "unknown" in r.name.lower()]
            assert len(unk_rows) == 1
            assert unk_rows[0].is_confirmed is False
            assert unk_rows[0].is_uncertain is True
    finally:
        engine.dispose()


def test_comprehensive_food_recipe_synonyms() -> None:
    """Verify expanded detector categories map cleanly to canonical recipe ingredients."""
    expected = {
        "raw chicken": "chicken",
        "prawns": "shrimp",
        "coriander leaves": "cilantro",
        "cantaloupe": "melon",
        "red bell pepper": "bell pepper",
        "red cabbage": "cabbage",
        "milk carton": "milk",
        "yellow bell pepper": "bell pepper",
    }
    for raw_name, canon in expected.items():
        assert normalize_ingredient_name(raw_name) == canon


def test_local_vlm_graceful_disabled_missing_and_cpu_skip(tmp_path: Path, monkeypatch) -> None:
    """Verify SmolVLM verifier handles disabled mode, missing snapshot, and allow_cpu=False cleanly."""
    snap_dir = PROJECT_ROOT / "ml_models" / "vlm"
    v_disabled = LocalVLMVerifier(model_dir=snap_dir, enabled=False)
    assert v_disabled.load_model() is False
    dummy_items = [{"name": "tomato", "raw_label": "tomato", "confidence": 0.9, "bbox": [0, 0, 50, 50]}]
    assert (
        v_disabled.verify_detections(
            cv2.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "fridge" / "test_fridge.jpg")),
            dummy_items,
            normalize_fn=lambda x: x,
        )
        == dummy_items
    )

    v_missing = LocalVLMVerifier(model_dir=tmp_path / "missing_vlm", enabled=True)
    assert v_missing.load_model() is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    v_cpu_skip = LocalVLMVerifier(model_dir=snap_dir, enabled=True, allow_cpu=False)
    assert v_cpu_skip.load_model() is False


def test_offline_yoloe_89_class_pe_loaded() -> None:
    """Verify rebuilt offline 89-class YOLOE prompt embeddings file exists and loads cleanly."""
    pe_path = PROJECT_ROOT / "ml_models" / "yolo" / "yoloe_food_pe.pt"
    assert pe_path.is_file()
    payload = torch.load(pe_path, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    assert len(payload["vocab"]) >= 80
    pe = payload["pe"]
    assert pe.ndim == 3
    assert pe.shape[0] == 1 and pe.shape[2] == 512
    assert pe.shape[1] == len(payload["vocab"])


def test_offline_crop_detect_fixes_red_bell_pepper_regression(tmp_path: Path) -> None:
    """Verify [14, 1032, 132, 1199] red bell pepper crop does not misclassify as broccoli offline."""
    fridge_img = PROJECT_ROOT / "tests" / "fixtures" / "fridge" / "test_fridge.jpg"
    if not fridge_img.is_file():
        return

    db_path = tmp_path / "crop_offline.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="offline-crop-test-secret-key-32-chars",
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
                "email": "crop_offline@example.com",
                "username": "crop_offline",
                "password": "Password123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {reg['tokens']['access_token']}"}
        up = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("test_fridge.jpg", fridge_img.read_bytes(), "image/jpeg")},
        )
        assert up.status_code == 201, up.text
        scan = up.json()

        crop_resp = client.post(
            f"/api/v1/scans/{scan['id']}/crop-detect",
            headers=headers,
            json={"bbox": {"x_min": 14.0, "y_min": 1032.0, "x_max": 132.0, "y_max": 1199.0}},
        )
        assert crop_resp.status_code == 200, crop_resp.text
        top_name = crop_resp.json()["top_detection"]["name"].lower()
        assert top_name != "broccoli"
        assert top_name in {"capsicum", "red bell pepper", "bell pepper"}
