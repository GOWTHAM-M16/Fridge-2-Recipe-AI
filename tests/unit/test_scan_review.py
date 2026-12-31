"""Exercise the scanner's review decisions offline without downloading weights."""

from datetime import UTC, datetime

import numpy as np
import pytest

from app.ai.crop_classifier import choose_label
from app.ai.local_vlm import LocalVLMVerifier
from app.ai.yolo_detector import (
    DetectedObject,
    YOLOv8IngredientDetector,
    fuse_cross_model_detections,
)
from app.core.config import Settings
from app.schemas.scan import DetectedIngredientResponse


def vote(tier, score, name="apple", *, model=None, seed=True, offset=0, status="supported"):
    det = DetectedObject(
        name=name,
        raw_label=name,
        confidence=score,
        bbox=[10 + offset, 10, 110 + offset, 110],
        mapping_status=status,
        is_uncertain=score < 0.65 or status != "supported",
        model_name=model or tier,
    )
    return tier, 1.0, 2, det, seed


def test_independent_support_can_resolve_a_borderline_detection():
    votes = [vote("T1", 0.62), vote("T2", 0.58, offset=4)]
    (result,) = fuse_cross_model_detections(votes)
    assert not result.is_uncertain
    assert result.confidence == 0.62
    assert fuse_cross_model_detections(votes, uncertain_below_confidence=0.8)[0].is_uncertain


@pytest.mark.parametrize(
    "second",
    [
        vote("T1_rare", 0.60),
        vote("T2", 0.60, model="T1"),
        vote("T2", 0.60, seed=False),
        vote("T2", 0.54),
        vote("T2", 0.60, offset=34),
        vote("T2", 0.61, status="uncertain"),
        vote("T2", 0.60, "orange"),
    ],
)
def test_correlated_weak_or_disputed_votes_still_need_review(second):
    assert fuse_cross_model_detections([vote("T1", 0.62), second])[0].is_uncertain


def test_agreement_does_not_hide_real_conflicts_or_unknowns():
    votes = [vote("T1", 0.75), vote("T2", 0.69)]
    weak = vote("T3", 0.40, "carrot")
    assert not fuse_cross_model_detections([*votes, weak])[0].is_uncertain
    assert fuse_cross_model_detections([votes[0], weak])[0].is_uncertain
    for rival in [vote("T3", 0.40, "orange"), vote("T3", 0.67, "carrot")]:
        result = fuse_cross_model_detections([*votes, rival])[0]
        assert result.is_uncertain and "conflict:" in result.raw_label
    close = [vote("T1", 0.94), vote("T2", 0.92, "carrot")]
    assert fuse_cross_model_detections(close)[0].is_uncertain
    for status in ["uncertain", "unknown_food"]:
        assert fuse_cross_model_detections([vote("T1", 0.97, status=status)])[0].is_uncertain


@pytest.mark.parametrize(
    "votes, scores, review",
    [
        ([vote("T1", 0.62), vote("T2", 0.59)], {}, False),
        ([vote("T1", 0.62)], {}, True),
        ([vote("T1", 0.62)], {"apple": 3.0, "pear": 0.3}, False),
        ([vote("T1", 0.62)], {"apple": 2.6, "pear": 2.2}, True),
        ([vote("T1", 0.52)], {"apple": 3.0}, True),
        ([vote("T1", 0.78), vote("T2", 0.7, "orange")], {"apple": 3.0}, True),
        ([vote("T1", 0.79)], {"apple": 0.1, "orange": 3.5}, True),
    ],
)
def test_local_review_preserves_agreement_and_flags_corrections(
    tmp_path, monkeypatch, votes, scores, review
):
    verifier = LocalVLMVerifier(model_dir=tmp_path)
    monkeypatch.setattr(verifier, "load_model", lambda: True)
    monkeypatch.setattr(verifier, "score_candidates", lambda *a, **kw: scores)
    detector = YOLOv8IngredientDetector(
        Settings(YOLO_UNCERTAIN_BELOW_CONFIDENCE=0.65), local_vlm=verifier
    )
    detector._model = object()
    monkeypatch.setattr(detector, "_run_single_model_for_fusion", lambda *a, **kw: (votes, []))
    image = np.random.default_rng(1).integers(0, 256, (160, 160, 3), dtype=np.uint8)
    (result,) = detector.detect(image).detections
    assert result.is_uncertain is review
    if scores.get("orange"):
        assert result.name == "orange"
        assert result.model_name == "SmolVLM"


@pytest.mark.parametrize(
    "model, raw, source, expected",
    [
        ("produce", "apple", "yolo", 0.83),
        ("produce", "apple", "manual", None),
        ("SmolVLM", "apple", "crop", None),
        ("produce", "apple (verified from orange)", "yolo", None),
        ("produce", "apple (crop review, was pear)", "yolo", None),
        ("produce+gemini", "apple", "yolo", 0.83),
    ],
)
def test_score_belongs_to_the_shown_label(model, raw, source, expected):
    now = datetime.now(UTC)
    item = DetectedIngredientResponse(
        id=1,
        scan_id=1,
        name="apple",
        raw_label=raw,
        confidence=0.83,
        source=source,
        detection_model=model,
        is_confirmed=False,
        is_uncertain=True,
        created_at=now,
        updated_at=now,
    ).model_dump()
    assert item["label_confidence"] == expected
    assert item["confidence"] == 0.83
    assert not item["is_confirmed"]


def test_siglip_requires_clear_support_for_the_exact_name():
    names = ["apple", "pomegranate", "strawberry"]
    det = vote("T2", 0.62)[3]
    strong = [2, -4, -2]
    resolved = choose_label(det, names, strong)
    assert not resolved.is_uncertain and resolved.confidence == det.confidence
    assert det.is_uncertain
    assert choose_label(det, names, [2, 1.7, -1]).is_uncertain
    assert choose_label(det, names, strong, uncertain_below_confidence=0.85).is_uncertain
    assert choose_label(vote("T2", 0.49)[3], names, strong).is_uncertain
    det.raw_label = "apple (conflict: peach)"
    assert choose_label(det, names, strong).is_uncertain
    pepper = vote("T2", 0.62, "red bell pepper")[3]
    assert choose_label(pepper, ["bell pepper", "pear"], [4, -2]).is_uncertain


def test_specific_label_does_not_inherit_the_score_of_a_generic_class():
    votes = [vote("T1", 0.93, "bell pepper"), vote("T4", 0.52, "red bell pepper")]
    (result,) = fuse_cross_model_detections(votes)
    assert result.name == "red bell pepper" and result.confidence == 0.52
    assert result.is_uncertain
    names = ["red bell pepper", "yellow bell pepper", "orange"]
    close = vote("T4", 0.62, "red bell pepper")[3]
    assert choose_label(close, names, [3.5, 3.2, -4]).is_uncertain
