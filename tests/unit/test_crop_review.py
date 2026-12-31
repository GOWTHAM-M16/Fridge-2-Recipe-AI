"""No network, detector weights or GPU required."""

import json

import numpy as np
import pytest

from app.ai import crop_classifier as crops
from app.ai.local_vlm import LocalVLMVerifier
from app.ai.yolo_detector import DetectedObject, YOLOv8IngredientDetector
from app.core.config import PROJECT_ROOT, Settings

LABELS = ["apple", "pomegranate", "strawberry"]


def item(name="apple", **kwargs):
    return DetectedObject(
        name=name,
        raw_label=kwargs.get("raw", name),
        confidence=kwargs.get("score", 0.94),
        bbox=[16, 16, 80, 80],
        mapping_status=kwargs.get("status", "supported"),
        is_uncertain=False,
        model_name="detector",
    )


def classifier(tmp_path):
    return crops.CropClassifier(tmp_path, {k: {"ingredient_name": k} for k in LABELS})


def test_relabel_has_own_score_and_requires_review():
    apple = item()
    fruit = crops.choose_label(apple, LABELS, [-3, 2, -4])
    assert fruit.name == "pomegranate" and fruit.is_uncertain
    assert fruit.confidence == pytest.approx(0.8808, abs=0.0001)
    assert fruit.model_name == crops.MODEL_ID and fruit.bbox == apple.bbox
    assert apple.name == "apple" and apple.confidence == 0.94


@pytest.mark.parametrize("values", [[0.6, 1.1, -1], [-8, -3, -9], [0, float("nan"), 2], [], [0, 1]])
def test_unclear_or_invalid_scores_leave_the_prediction_intact(values):
    apple = item()
    assert crops.choose_label(apple, LABELS, values) is apple


def test_confident_detection_needs_more_evidence_and_ambiguous_conflicts_get_review():
    apple = item()
    assert crops.choose_label(apple, LABELS, [-1.1, 2, -3]) is apple
    ambiguous = crops.choose_label(apple, LABELS, [-6, 2, 1])
    assert ambiguous.name == "apple" and ambiguous.is_uncertain
    assert "conflict" in ambiguous.raw_label
    assert crops.choose_label(item(score=0.4), LABELS, [-1.1, 2, -3]).name == "pomegranate"


def test_same_family_keeps_specific_label():
    pepper = item("yellow bell pepper")
    assert crops.choose_label(pepper, ["capsicum", "apple"], [5, -6]) is pepper


def test_scaled_border_crop_is_rgb_and_empty_regions_are_skipped():
    src = np.full((40, 60, 3), [110, 80, 20], dtype=np.uint8)
    crop = crops.crop_region(src, [0, 0, 40, 60], 2, 3)
    assert crop.size == (23, 23) and crop.getpixel((0, 0)) == (20, 80, 110)
    assert crops.crop_region(src, [4, 4, 4, 8], 1, 1) is None
    assert crops.crop_region(src, [50, 50, 200, 200], 1, 1) is None


def test_inference_is_batched_and_skips_uncertain_containers(tmp_path, monkeypatch):
    model = classifier(tmp_path)
    calls = []

    def classify(images, device):
        calls.append(len(images))
        return [[-5, 1, -6]] * len(images)

    monkeypatch.setattr(model, "_classify", classify)
    container = item("bowl", status="uncertain")
    result = model.refine(
        np.ones((100, 100, 3), np.uint8), [item() for _ in range(9)] + [container]
    )
    assert calls == [8, 1] and result[-1] is container
    assert all(row.name == "pomegranate" for row in result[:-1])


def test_inference_failure_does_not_return_half_a_scan(tmp_path, monkeypatch):
    model = classifier(tmp_path)

    def classify(images, device):
        if len(images) == 1:
            raise RuntimeError("CUDA out of memory")
        return [[-5, 2, -8]] * len(images)

    monkeypatch.setattr(model, "_classify", classify)
    src = np.ones((100, 100, 3), np.uint8)
    items = [item() for _ in range(9)]
    assert model.refine(src, items) is items
    assert all(d.name == "apple" for d in items)
    with pytest.raises(RuntimeError):
        model.refine(src, items, strict=True)


def test_activation_needs_complete_local_files_and_matching_revision(tmp_path):
    for file in crops.FILES:
        (tmp_path / file).touch()
    assert not crops.active(tmp_path)
    (tmp_path / "enabled").write_text("old")
    assert not crops.active(tmp_path)
    (tmp_path / "enabled").write_text(crops.REVISION)
    assert crops.active(tmp_path)
    (tmp_path / "tokenizer.json").unlink()
    assert not crops.active(tmp_path)


@pytest.mark.parametrize(
    "name,raw",
    [
        ("apple", "apple"),
        ("strawberry", "strawberry (conflict: apple)"),
    ],
)
def test_verifier_compares_fruit_even_when_confident(tmp_path, monkeypatch, name, raw):
    verifier = LocalVLMVerifier(model_dir=tmp_path)
    monkeypatch.setattr(verifier, "load_model", lambda: True)

    def score(image, primary, candidates, *, force_check_twins):
        assert primary == name and force_check_twins and "pomegranate" in candidates
        return {primary: 2.4, "pomegranate": 4.9}

    monkeypatch.setattr(verifier, "score_candidates", score)
    result = verifier.verify_detections(
        np.ones((100, 100, 3), np.uint8),
        [{"name": name, "raw_label": raw, "bbox": [5, 5, 80, 80], "confidence": 0.94}],
        normalize_fn=lambda n: n,
    )
    assert result[0]["name"] == "pomegranate" and result[0]["is_uncertain"]


def test_runtime_runs_only_one_verifier(tmp_path, monkeypatch):
    review = classifier(tmp_path)
    monkeypatch.setattr(review, "_classify", lambda *a: [[-4, 2, -5]])
    detector = YOLOv8IngredientDetector(Settings(), crop_classifier=review, local_vlm=object())
    detector._model = object()
    monkeypatch.setattr(
        detector,
        "_run_single_model_for_fusion",
        lambda *a, **kw: ([("T2", 1, 3, item(), True)], []),
    )
    result = detector.detect(
        np.random.default_rng(71).integers(0, 250, (100, 100, 3), dtype=np.uint8)
    )
    assert len(result.detections) == 1 and result.detections[0].name == "pomegranate"


def test_region_fixture_and_one_prediction_per_object(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts"))
    from check_scanner import matches

    regions = json.loads((PROJECT_ROOT / "tests/fixtures/fridge_regions.json").read_bytes())
    assert len(regions) == 10 and sum(len(r["spots"]) for r in regions.values()) == 82
    for name, scene in regions.items():
        assert (PROJECT_ROOT / "tests" / "fixtures" / "fridge" / name).is_file()
        for _, x, y, u, v in scene["spots"]:
            assert 0 <= x < u <= scene["width"] and 0 <= y < v <= scene["height"]
    assert len(matches([["bell pepper", 16, 16, 80, 80]] * 2, [item("capsicum")])) == 1
    assert not matches([["egg", 16, 16, 80, 80]], [item()])


def test_setup_checks_for_weights_and_rejects_regressions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts"))
    import check_scanner as scanner

    cfg = Settings(ML_MODELS_DIR=tmp_path, YOLO_MODEL_PATH=tmp_path / "model.pt")
    monkeypatch.setattr(scanner, "Settings", lambda: cfg)
    monkeypatch.setattr("sys.argv", ["check_scanner.py", "--setup"])

    def mock_download(directory):
        directory.mkdir(parents=True, exist_ok=True)
        for name in crops.FILES:
            (directory / name).touch()

    monkeypatch.setattr(scanner, "download", mock_download)
    directory = crops.model_directory(tmp_path)
    with pytest.raises(SystemExit, match="No local YOLO"):
        scanner.main()
    assert not directory.exists()
    cfg.YOLO_MODEL_PATH.touch()
    results = iter(
        [
            {"before": 39, "after": 43, "lost": 0},
            {"before": 49, "after": 48, "lost": 1},
            {"before": 43, "after": 48, "lost": 1},
            {"before": 43, "after": 47, "lost": 0},
        ]
    )
    monkeypatch.setattr(scanner, "compare", lambda *_: next(results))
    for _ in range(3):
        scanner.main()
        assert not crops.active(directory)
    scanner.main()
    assert crops.active(directory)
    monkeypatch.setattr("sys.argv", ["check_scanner.py", "--disable"])
    scanner.main()
    assert not crops.active(directory)
    assert (directory / crops.FILES[0]).exists()


def test_optional_tokenizer_failure_is_isolated_until_restart(tmp_path, monkeypatch):
    model = classifier(tmp_path)
    calls = []

    class TokenizerFailure(Exception):
        pass

    def broken(frames, device):
        calls.append(device)
        raise TokenizerFailure("Malformed tokenizer")

    monkeypatch.setattr(model, "_classify", broken)
    frame = np.zeros((90, 90, 3), np.uint8)
    items = [item()]
    for _ in range(2):
        assert model.refine(frame, items) is items
    assert calls == ["cpu"]
    with pytest.raises(TokenizerFailure, match="Malformed tokenizer"):
        model.refine(frame, items, strict=True)
