"""Unit and integration tests for privacy-safe correction feedback and memory management."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect

from app.ai.yolo_detector import (
    BaseIngredientDetector,
    DetectedObject,
    DetectionResult,
)
from app.core.config import Settings
from app.db.init_db import upgrade_database
from app.db.session import create_session_factory, create_sqlalchemy_engine
from app.main import create_app
from app.models.feedback import DetectionFeedback


class _StubFeedbackDetector(BaseIngredientDetector):
    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_model(self) -> None:
        self._loaded = True

    def detect(self, image_bgr, *, scale_x=1.0, scale_y=1.0, conf_threshold=None) -> DetectionResult:
        self._loaded = True
        return DetectionResult(
            detections=[
                DetectedObject(
                    name="orange",
                    raw_label="orange",
                    confidence=0.61,
                    bbox=[40.0, 50.0, 140.0, 150.0],
                    mapping_status="supported",
                    is_uncertain=True,
                ),
                DetectedObject(
                    name="potato",
                    raw_label="potato",
                    confidence=0.58,
                    bbox=[200.0, 60.0, 320.0, 180.0],
                    mapping_status="supported",
                    is_uncertain=True,
                ),
            ],
            unsupported_detections=[],
            detection_ms=6.2,
            model_name="stub-detector",
        )


def _sample_jpg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 480), color=(90, 140, 80)).save(buf, format="JPEG")
    return buf.getvalue()


def test_correction_feedback_logs_anonymized_events_and_respects_opt_out(tmp_path: Path) -> None:
    """Verify corrections store normalized ratios without PII and honor opt-out config."""
    db_path = tmp_path / "feedback.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    engine = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("detection_feedback")}
        assert "user_id" not in cols
        assert "image_filename" not in cols
        assert "email" not in cols
        assert {"anonymized_scan_hash", "feedback_action", "norm_x_min", "norm_y_max"}.issubset(cols)
    finally:
        engine.dispose()

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="feedback-privacy-test-secret-key-length-32",
            PRELOAD_AI_MODELS=False,
            ENABLE_CORRECTION_FEEDBACK=True,
        )
    )
    app.state.ai_registry.detector = _StubFeedbackDetector()

    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "privacy@example.com", "username": "privacyuser", "password": "StrongPassword1"},
        )
        headers = {"Authorization": f"Bearer {reg.json()['tokens']['access_token']}"}
        scan = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge.jpg", _sample_jpg(), "image/jpeg")},
        ).json()
        scan_id = scan["id"]
        orange_item = next(i for i in scan["ingredients"] if i["name"] == "orange")
        potato_item = next(i for i in scan["ingredients"] if i["name"] == "potato")

        # 1. Correct mislabeled ingredient + confirm
        upd = client.patch(
            f"/api/v1/scans/{scan_id}/ingredients/{orange_item['id']}",
            headers=headers,
            json={"name": "apple", "is_confirmed": True, "is_uncertain": False},
        )
        assert upd.status_code == 200
        assert upd.json()["label_confidence"] is None
        assert upd.json()["source"] == "manual"

        # 2. Delete false positive
        rem = client.delete(
            f"/api/v1/scans/{scan_id}/ingredients/{potato_item['id']}",
            headers=headers,
        )
        assert rem.status_code == 200

        # 3. Add manual ingredient
        man = client.post(
            f"/api/v1/scans/{scan_id}/ingredients",
            headers=headers,
            json={"name": "egg", "bbox": {"x_min": 320, "y_min": 240, "x_max": 448, "y_max": 360}},
        )
        assert man.status_code == 201

    session_factory = app.state.session_factory
    with session_factory() as session:
        rows = session.query(DetectionFeedback).all()
        actions = {r.feedback_action: r for r in rows}
        assert "label_corrected" in actions
        assert actions["label_corrected"].original_label == "orange"
        assert actions["label_corrected"].corrected_label == "apple"
        assert 0.0 <= actions["label_corrected"].norm_x_min <= 1.0
        assert "deleted_false_positive" in actions
        assert actions["deleted_false_positive"].corrected_label is None
        assert "manual_added" in actions
        assert actions["manual_added"].corrected_label == "egg"
        assert len(actions["label_corrected"].anonymized_scan_hash) == 64

    # Verify opt-out suppresses any further feedback persistence
    app_optout = create_app(
        Settings(
            DATABASE_URL=db_url,
            STORAGE_DIR=tmp_path / "storage",
            SECRET_KEY="feedback-privacy-test-secret-key-length-32",
            PRELOAD_AI_MODELS=False,
            ENABLE_CORRECTION_FEEDBACK=False,
        )
    )
    app_optout.state.ai_registry.detector = _StubFeedbackDetector()
    with TestClient(app_optout) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "privacy@example.com", "password": "StrongPassword1"},
        )
        headers = {"Authorization": f"Bearer {login.json()['tokens']['access_token']}"}
        scan2 = client.post(
            "/api/v1/scans",
            headers=headers,
            files={"file": ("fridge2.jpg", _sample_jpg(), "image/jpeg")},
        ).json()
        client.post(
            f"/api/v1/scans/{scan2['id']}/ingredients",
            headers=headers,
            json={"name": "carrot"},
        )

    check_engine = create_sqlalchemy_engine(Settings(DATABASE_URL=db_url))
    try:
        sf = create_session_factory(check_engine)
        with sf() as session:
            assert session.query(DetectionFeedback).count() == len(rows)
    finally:
        check_engine.dispose()


def test_hardware_telemetry_and_llm_preload_opt_out(tmp_path: Path) -> None:
    """Verify startup can skip preloading Qwen2 LLM for low-RAM savings and report hardware."""
    db_path = tmp_path / "hw.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    upgrade_database("head", database_url=db_url)

    app = create_app(
        Settings(
            DATABASE_URL=db_url,
            CHROMA_PERSIST_DIR=tmp_path / "chroma",
            PRELOAD_AI_MODELS=True,
            PRELOAD_LLM_ON_STARTUP=False,
        )
    )
    with TestClient(app) as client:
        resp = client.get("/api/v1/health/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["yolo_loaded"] is True
        assert body["embedding_model_loaded"] is True
        assert body["llm_loaded"] is False
        assert body["process_rss_mb"] > 0.0
