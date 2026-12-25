"""Phase 5 unit tests: OpenCV image validation/preprocessing and YOLOv8 detection."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.ai.image_processor import ImageProcessor
from app.ai.yolo_detector import ClassMappingConfig, YOLOv8IngredientDetector
from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import DomainValidationError


def _make_image_bytes(
    *,
    fmt: str = "JPEG",
    size: tuple[int, int] = (320, 240),
    mode: str = "RGB",
) -> bytes:
    color = (120, 200, 90, 255) if mode == "RGBA" else (120, 200, 90)
    img = Image.new(mode, size, color=color)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_image_processor_validates_formats_sizes_and_security(tmp_path: Path) -> None:
    """Verify JPEG/PNG/WebP preprocessing, RGBA conversion, and malicious upload rejection."""
    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        MAX_UPLOAD_SIZE_MB=1,
        MAX_IMAGE_DIMENSION=1000,
    )
    processor = ImageProcessor(settings)

    # Empty upload rejected
    with pytest.raises(DomainValidationError):
        processor.validate_and_preprocess_upload(raw_bytes=b"", user_id=1)

    # Disguised HTML/script upload rejected
    with pytest.raises(DomainValidationError):
        processor.validate_and_preprocess_upload(
            raw_bytes=b"<html><script>alert(1)</script></html>",
            user_id=1,
        )

    # Tiny dimensions rejected
    with pytest.raises(DomainValidationError):
        processor.validate_and_preprocess_upload(
            raw_bytes=_make_image_bytes(fmt="PNG", size=(16, 16)),
            user_id=1,
        )

    # Excessive dimensions rejected
    with pytest.raises(DomainValidationError):
        processor.validate_and_preprocess_upload(
            raw_bytes=_make_image_bytes(fmt="PNG", size=(1200, 400)),
            user_id=1,
        )

    # Valid RGBA PNG and WebP normalized cleanly with randomized filenames
    for fmt in ("JPEG", "PNG", "WEBP"):
        mode = "RGBA" if fmt == "PNG" else "RGB"
        res = processor.validate_and_preprocess_upload(
            raw_bytes=_make_image_bytes(fmt=fmt, size=(400, 300), mode=mode),
            user_id=7,
        )
        assert res.image_format == fmt
        assert res.width == 400
        assert res.height == 300
        assert res.stored_path.is_file()
        assert res.normalized_rgb_float.dtype == np.float32
        assert 0.0 <= float(res.normalized_rgb_float.min()) <= 1.0
        assert float(res.normalized_rgb_float.max()) <= 1.0

    # Directory traversal blocked
    with pytest.raises(DomainValidationError):
        processor.resolve_user_image_path(user_id=7, stored_filename="../other.jpg")


def test_class_mapping_handles_supported_uncertain_and_unsupported() -> None:
    """Verify configurable class mapping distinguishes food, containers, and unsupported labels."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")

    name, status, uncertain = mapping.map_label(
        raw_label="apple", confidence=0.82, default_threshold=0.25
    )
    assert (name, status, uncertain) == ("apple", "supported", False)

    name_b, status_b, uncertain_b = mapping.map_label(
        raw_label="bottle", confidence=0.75, default_threshold=0.25
    )
    assert status_b == "uncertain"
    assert uncertain_b is True
    assert name_b is not None

    name_ign, status_ign, _ = mapping.map_label(
        raw_label="person", confidence=0.95, default_threshold=0.25
    )
    assert (name_ign, status_ign) == (None, "ignored")

    name_unk, status_unk, uncertain_unk = mapping.map_label(
        raw_label="bicycle", confidence=0.95, default_threshold=0.25
    )
    assert (name_unk, status_unk, uncertain_unk) == (None, "unsupported", True)


def test_real_yolov8_detector_loads_once_and_runs_inference() -> None:
    """Verify real YOLOv8 model loads once from ml_models/yolo/yolov8n.pt and runs inference."""
    settings = Settings()
    detector = YOLOv8IngredientDetector(settings)
    detector.load_model()
    assert detector.is_loaded is True

    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.detect(blank_bgr, scale_x=1.5, scale_y=1.5)
    assert result.model_name == settings.YOLO_MODEL_PATH.name
    assert result.detection_ms >= 0.0
    # Blank image must not hallucinate any ingredients
    assert result.detections == []


def test_class_mapping_rejects_low_confidence_below_50() -> None:
    """Verify ingredients below default 0.50 confidence are rejected rather than confirmed."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")

    assert mapping.map_label(
        raw_label="apple", confidence=0.45, default_threshold=0.50
    ) == (None, "below_threshold", True)
    assert mapping.map_label(
        raw_label="apple", confidence=0.55, default_threshold=0.50
    ) == ("apple", "supported", False)


def test_deduplicate_detections_suppresses_overlapping_and_nested_boxes() -> None:
    """Verify NMS dedupe removes duplicate class overlaps and nested box duplicates."""
    from app.ai.yolo_detector import DetectedObject, deduplicate_detections

    candidates = [
        (
            2,
            DetectedObject(
                name="tomato",
                raw_label="Tomato",
                confidence=0.88,
                bbox=[100.0, 100.0, 220.0, 220.0],
                mapping_status="supported",
                is_uncertain=False,
            ),
        ),
        (
            1,
            DetectedObject(
                name="apple",
                raw_label="apple",
                confidence=0.91,
                bbox=[104.0, 102.0, 218.0, 219.0],
                mapping_status="supported",
                is_uncertain=False,
            ),
        ),
        (
            2,
            DetectedObject(
                name="tomato",
                raw_label="Tomato",
                confidence=0.61,
                bbox=[120.0, 120.0, 200.0, 200.0],
                mapping_status="supported",
                is_uncertain=False,
            ),
        ),
        (
            2,
            DetectedObject(
                name="carrot",
                raw_label="carrot",
                confidence=0.82,
                bbox=[300.0, 100.0, 420.0, 180.0],
                mapping_status="supported",
                is_uncertain=False,
            ),
        ),
    ]

    kept = deduplicate_detections(candidates, iou_threshold=0.45, containment_threshold=0.72)
    assert [item.name for item in kept] == ["tomato", "carrot"]


def test_normalize_gemini_ingredient_and_box_validation() -> None:
    """Verify Gemini label normalization, box validation, and overlap-safe merging."""
    from app.ai.gemini_verifier import (
        GeminiMissedIngredient,
        merge_missed_gemini_detections,
        normalize_ingredient_name,
        validate_normalized_box_2d,
    )

    assert normalize_ingredient_name("Fresh Eggs.") == "egg"
    assert normalize_ingredient_name("Red Bell Peppers!") == "red bell pepper"
    assert normalize_ingredient_name("Green Apple") == "apple"
    assert normalize_ingredient_name("refrigerator shelf") is None
    assert normalize_ingredient_name("uncertain") is None
    assert normalize_ingredient_name("") is None

    # Textureless blank canvas must NEVER return fabricated bounding boxes
    blank_bgr = np.zeros((400, 600, 3), dtype=np.uint8)
    assert (
        validate_normalized_box_2d(
            [100, 100, 300, 300],
            orig_width=600,
            orig_height=400,
            infer_bgr=blank_bgr,
            scale_x=1.0,
            scale_y=1.0,
        )
        is None
    )

    # Textured region with valid normalized 0-1000 box scales cleanly to pixel coordinates
    textured = np.random.default_rng(42).integers(20, 235, size=(400, 600, 3), dtype=np.uint8)
    scaled = validate_normalized_box_2d(
        [100, 200, 350, 450],
        orig_width=1200,
        orig_height=800,
        infer_bgr=textured,
        scale_x=2.0,
        scale_y=2.0,
    )
    assert scaled == [240.0, 80.0, 540.0, 280.0]

    # Invalid degenerate / oversized boxes rejected cleanly
    assert (
        validate_normalized_box_2d(
            [0, 0, 980, 980],
            orig_width=1200,
            orig_height=800,
            infer_bgr=textured,
            scale_x=2.0,
            scale_y=2.0,
        )
        is None
    )

    # Overlap & family dedup removes redundant Gemini predictions while keeping genuine missed items
    merged = merge_missed_gemini_detections(
        existing_boxes=[("apple", [100.0, 100.0, 220.0, 220.0])],
        missed_items=[
            GeminiMissedIngredient(
                name="apple",
                raw_name="green apple",
                confidence=0.95,
                needs_verification=False,
                bbox=[105.0, 102.0, 218.0, 219.0],
            ),
            GeminiMissedIngredient(
                name="red bell pepper",
                raw_name="red bell pepper",
                confidence=0.92,
                needs_verification=False,
                bbox=[300.0, 120.0, 420.0, 240.0],
            ),
            GeminiMissedIngredient(
                name="milk",
                raw_name="milk",
                confidence=0.72,
                needs_verification=True,
                bbox=None,
            ),
            GeminiMissedIngredient(
                name="apple",
                raw_name="apple",
                confidence=0.80,
                needs_verification=True,
                bbox=None,
            ),
        ],
    )
    assert [m.name for m in merged] == ["red bell pepper", "milk"]


def test_gemini_verifier_degrades_gracefully_without_key() -> None:
    """Verify missing GEMINI_API_KEY disables secondary calls without breaking local scans."""
    import asyncio

    from app.ai.gemini_verifier import GeminiVisionVerifier

    verifier = GeminiVisionVerifier(Settings(GEMINI_API_KEY=""))
    assert verifier.is_configured is False
    img = np.random.default_rng(7).integers(10, 240, size=(240, 320, 3), dtype=np.uint8)
    result = asyncio.run(
        verifier.analyze_scan_image(
            image_bgr=img,
            orig_width=320,
            orig_height=240,
            scale_x=1.0,
            scale_y=1.0,
            known_detections=[],
            uncertain_boxes=[],
        )
    )
    assert result.available is False


def test_real_detector_rejects_uniform_solid_color_canvas() -> None:
    """Verify uniform featureless walls or solid canvases do not hallucinate food objects."""
    detector = YOLOv8IngredientDetector(Settings())
    solid_bgr = np.full((240, 320, 3), (190, 210, 200), dtype=np.uint8)
    result = detector.detect(solid_bgr)
    assert result.detections == []


def test_12_class_mapping_supports_cabbage_and_capsicum() -> None:
    """Verify 12-class cabbage and capsicum/bell pepper mappings resolve cleanly."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")

    assert mapping.map_label(
        raw_label="cabbage", confidence=0.72, default_threshold=0.50
    ) == ("cabbage", "supported", False)
    for raw in ("capsicum", "bell pepper", "bell pepper/capsicum"):
        assert mapping.map_label(
            raw_label=raw, confidence=0.78, default_threshold=0.50
        ) == ("capsicum", "supported", False)


def test_deduplicate_detections_suppresses_high_iom_partial_duplicates() -> None:
    """Verify overlapping same-object predictions with high IoM are collapsed."""
    from app.ai.yolo_detector import DetectedObject, deduplicate_detections

    candidates = [
        (
            2,
            DetectedObject(
                name="banana",
                raw_label="banana",
                confidence=0.695,
                bbox=[245.03, 190.73, 394.42, 275.84],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
        ),
        (
            2,
            DetectedObject(
                name="banana",
                raw_label="banana",
                confidence=0.599,
                bbox=[304.44, 214.24, 443.15, 278.36],
                mapping_status="supported",
                is_uncertain=True,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
        ),
        (
            1,
            DetectedObject(
                name="egg",
                raw_label="egg",
                confidence=0.92,
                bbox=[480.0, 220.0, 560.0, 310.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="best.pt",
            ),
        ),
    ]

    kept = deduplicate_detections(candidates)
    assert [(item.name, item.model_name) for item in kept] == [
        ("banana", "fridge2recipe_yolov8m_best.pt"),
        ("egg", "best.pt"),
    ]


def test_expanded_multi_product_class_mapping() -> None:
    """Verify 63-class produce, smart-fridge, and open-vocab packaged food mappings."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")
    expected = [
        ("eggplant", "eggplant"),
        ("beetroot", "beetroot"),
        ("red bell pepper", "red bell pepper"),
        ("yellow bell pepper", "yellow bell pepper"),
        ("red cabbage", "red cabbage"),
        ("red onion", "red onion"),
        ("yogurt", "yogurt"),
        ("milk carton", "milk"),
        ("ketchup bottle", "ketchup"),
        ("juice bottle", "juice"),
        ("paneer", "paneer"),
    ]
    for raw, canonical in expected:
        assert mapping.map_label(
            raw_label=raw, confidence=0.72, default_threshold=0.50
        ) == (canonical, "supported", False)


def test_open_vocab_mappings_and_respect_class_floor_flag() -> None:
    """Verify open-vocab food tokens map cleanly and bypass the 0.50 floor only when disabled."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")

    expected = [
        ("leek", "leek"),
        ("parsley", "parsley"),
        ("cilantro", "cilantro"),
        ("mint", "mint"),
        ("okra", "okra"),
        ("yogurt cup", "yogurt"),
        ("butter stick", "butter"),
        ("cheese block", "cheese"),
        ("bread loaf", "bread"),
        ("raw meat", "meat"),
        ("mustard bottle", "mustard"),
        ("mayonnaise jar", "mayonnaise"),
    ]
    for raw, canonical in expected:
        assert mapping.map_label(
            raw_label=raw,
            confidence=0.40,
            default_threshold=0.36,
            respect_class_floor=False,
        ) == (canonical, "supported", False)

    assert mapping.map_label(
        raw_label="mustard bottle",
        confidence=0.40,
        default_threshold=0.36,
        respect_class_floor=True,
    ) == (None, "below_threshold", True)


def test_fuse_cross_model_preserves_overlapping_different_ingredients() -> None:
    """Different overlapping ingredients (leek behind tomato) must NOT be merged or dropped."""
    from app.ai.yolo_detector import DetectedObject, fuse_cross_model_detections

    candidates = [
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.90,
                bbox=[213.0, 151.0, 276.0, 209.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
        (
            "T4",
            1.0,
            1,
            DetectedObject(
                name="leek",
                raw_label="leek",
                confidence=0.45,
                bbox=[118.0, 72.0, 359.0, 201.0],
                mapping_status="supported",
                is_uncertain=True,
                model_name="yoloe-11m-seg.pt",
            ),
            True,
        ),
    ]

    kept = fuse_cross_model_detections(candidates)
    names = {item.name for item in kept}
    assert names == {"tomato", "leek"}


def test_fuse_cross_model_flags_conflict_and_drops_wrapper_box() -> None:
    """Conflicting same-object predictions flag Needs Verification and drop multi-item wrappers."""
    from app.ai.yolo_detector import DetectedObject, fuse_cross_model_detections

    candidates = [
        # Same physical red bell pepper boxed as tomato (T1) and red bell pepper (T4)
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.78,
                bbox=[239.0, 115.0, 301.0, 183.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
        (
            "T4",
            1.0,
            1,
            DetectedObject(
                name="red bell pepper",
                raw_label="red bell pepper",
                confidence=0.40,
                bbox=[240.0, 114.0, 300.0, 182.0],
                mapping_status="supported",
                is_uncertain=True,
                model_name="yoloe-11m-seg.pt",
            ),
            False,
        ),
        # Two tight tomatoes plus one giant wrapper tomato spanning both
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.93,
                bbox=[10.0, 10.0, 60.0, 60.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.91,
                bbox=[70.0, 10.0, 120.0, 60.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.58,
                bbox=[5.0, 5.0, 125.0, 65.0],
                mapping_status="supported",
                is_uncertain=True,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
    ]

    kept = fuse_cross_model_detections(candidates)
    assert len(kept) == 3  # 2 tight tomatoes + 1 conflicted box; wrapper dropped!
    conflicted = [item for item in kept if "conflict:" in item.raw_label]
    assert len(conflicted) == 1
    assert conflicted[0].is_uncertain is True
    assert "red bell pepper" in conflicted[0].raw_label


def test_merge_missed_gemini_preserves_overlapping_different_foods() -> None:
    """Overlapping distinct missed foods (green onion) are preserved while duplicates are dropped."""
    from app.ai.gemini_verifier import GeminiMissedIngredient, merge_missed_gemini_detections

    existing = [("tomato", [213.0, 151.0, 276.0, 209.0])]
    missed = [
        GeminiMissedIngredient(
            name="green onion",
            raw_name="green onion",
            confidence=0.88,
            needs_verification=False,
            bbox=[118.0, 72.0, 359.0, 201.0],
        ),
        GeminiMissedIngredient(
            name="cherry tomato",
            raw_name="cherry tomato",
            confidence=0.82,
            needs_verification=False,
            bbox=[215.0, 153.0, 274.0, 208.0],
        ),
    ]
    merged = merge_missed_gemini_detections(existing_boxes=existing, missed_items=missed)
    assert [m.name for m in merged] == ["green onion"]


def test_open_vocab_strong_bell_pepper_overrides_tomato_bias_and_stays_uncertain() -> None:
    """High-conf T4 red bell pepper overrides T1/T2 tomato bias while flagging conflict."""
    from app.ai.yolo_detector import DetectedObject, fuse_cross_model_detections

    candidates = [
        (
            "T1",
            1.0,
            3,
            DetectedObject(
                name="tomato",
                raw_label="tomato",
                confidence=0.86,
                bbox=[16.0, 1035.0, 129.0, 1197.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="fridge2recipe_yolov8m_best.pt",
            ),
            True,
        ),
        (
            "T4",
            1.0,
            1,
            DetectedObject(
                name="red bell pepper",
                raw_label="red bell pepper",
                confidence=0.82,
                bbox=[17.0, 1048.0, 128.0, 1194.0],
                mapping_status="supported",
                is_uncertain=False,
                model_name="yoloe-11m-seg.pt",
            ),
            True,
        ),
    ]

    kept = fuse_cross_model_detections(candidates)
    assert len(kept) == 1
    assert kept[0].name == "red bell pepper"
    assert kept[0].is_uncertain is True
    assert "conflict: tomato" in kept[0].raw_label


def test_smart_fridge_specialist_mapping_excludes_noisy_produce() -> None:
    """Verify T3 specialist filter focuses on non-produce fridge staples rather than leafy/produce classes."""
    mapping = ClassMappingConfig(PROJECT_ROOT / "data" / "mappings" / "ingredient_classes.json")
    for staple in ("egg", "milk", "butter", "cheese", "chicken", "paneer"):
        assert mapping.is_fridge_specialist(staple) is True
    for noisy_produce in ("cabbage", "green chilly", "carrot", "green leaves"):
        assert mapping.is_fridge_specialist(noisy_produce) is False
