"""YOLOv8 ingredient detection service with configurable class mapping and strict NMS dedupe."""

import gc
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import cv2
import numpy as np

from app.core.config import Settings

if TYPE_CHECKING:
    from app.ai.crop_classifier import CropClassifier
    from app.ai.local_vlm import LocalVLMVerifier

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DetectedObject:
    """Single detection mapped into Fridge2Recipe-AI ingredient semantics."""

    name: str
    raw_label: str
    confidence: float
    bbox: list[float]  # [x_min, y_min, x_max, y_max] in original image coordinates
    mapping_status: str  # "supported" | "uncertain"
    is_uncertain: bool
    model_name: str = ""


@dataclass(slots=True)
class UnsupportedDetectionSummary:
    """Summary of raw YOLO detections outside supported food classes."""

    raw_label: str
    confidence: float
    reason: str


@dataclass(slots=True)
class DetectionResult:
    """Output produced by an ingredient detector implementation."""

    detections: list[DetectedObject] = field(default_factory=list)
    unsupported_detections: list[UnsupportedDetectionSummary] = field(default_factory=list)
    detection_ms: float = 0.0
    model_name: str = ""


SPECIFICITY_BONUS: dict[str, float] = {
    "red bell pepper": 0.08,
    "yellow bell pepper": 0.08,
    "green bell pepper": 0.08,
    "orange bell pepper": 0.08,
    "cherry tomato": 0.05,
    "red onion": 0.06,
    "green onion": 0.06,
    "red cabbage": 0.06,
    "sweet potato": 0.04,
    "pomegranate": 0.08,
    "beetroot": 0.08,
    "radish": 0.08,
    "grapefruit": 0.08,
    "cauliflower": 0.08,
    "avocado": 0.08,
    "parsley": 0.08,
    "kale": 0.08,
    "leek": 0.08,
    "parsnip": 0.08,
    "milk carton": 0.08,
    "raw chicken": 0.08,
}

KNOWN_CONFUSION_FAMILIES: set[frozenset[str]] = {
    frozenset({"tomato", "bell pepper"}),
    frozenset({"tomato", "apple"}),
    frozenset({"tomato", "orange"}),
    frozenset({"tomato", "radish"}),
    frozenset({"tomato", "beetroot"}),
    frozenset({"tomato", "grapefruit"}),
    frozenset({"apple", "radish"}),
    frozenset({"apple", "pomegranate"}),
    frozenset({"orange", "pomegranate"}),
    frozenset({"orange", "grapefruit"}),
    frozenset({"carrot", "sweet potato"}),
    frozenset({"onion", "potato"}),
    frozenset({"onion", "radish"}),
    frozenset({"cabbage", "apple"}),
    frozenset({"cabbage", "lettuce"}),
    frozenset({"cabbage", "cauliflower"}),
    frozenset({"broccoli", "cauliflower"}),
    frozenset({"orange", "banana"}),
    frozenset({"apple", "orange"}),
    frozenset({"cucumber", "zucchini"}),
    frozenset({"cucumber", "bell pepper"}),
    frozenset({"lemon", "melon"}),
}


def canonical_ingredient_family(name: str) -> str:
    """Group color/variety subtypes into a family key for class-aware NMS and conflict checks."""
    n = (name or "").strip().lower()
    if n in {
        "red bell pepper",
        "yellow bell pepper",
        "green bell pepper",
        "orange bell pepper",
        "capsicum",
        "bell pepper",
        "bell pepper/capsicum",
    }:
        return "bell pepper"
    if n in {"red onion", "onion"}:
        return "onion"
    if n in {"red cabbage", "cabbage"}:
        return "cabbage"
    if n in {"cherry tomato", "tomato"}:
        return "tomato"
    if n in {"green chili", "red chili", "chili", "chili pepper", "green chilly"}:
        return "chili"
    if n in {"green leaves", "romaine lettuce", "lettuce"}:
        return "lettuce"
    if n in {"milk carton", "milk bottle", "milk"}:
        return "milk"
    if n in {"raw chicken", "chicken"}:
        return "chicken"
    if n in {"raw meat", "meat"}:
        return "meat"
    if n in {"unknown food", "unknown / unrecognized food", "unrecognized food"}:
        return "unknown food"
    return n


def compute_box_area(box: list[float]) -> float:
    """Return strictly positive area of an `[x1, y1, x2, y2]` box."""
    return max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))


def compute_box_overlap(
    box_a: list[float],
    box_b: list[float],
) -> tuple[float, float]:
    """Return `(iou, intersection_over_min_area)` between two `[x1, y1, x2, y2]` boxes."""
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    inter_w = max(0.0, x_right - x_left)
    inter_h = max(0.0, y_bottom - y_top)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0, 0.0

    area_a = compute_box_area(box_a)
    area_b = compute_box_area(box_b)
    union_area = area_a + area_b - inter_area
    iou = inter_area / union_area if union_area > 0.0 else 0.0
    iom = inter_area / min(area_a, area_b)
    return iou, iom


def deduplicate_detections(
    candidates: list[tuple[int, DetectedObject]],
    *,
    iou_threshold: float = 0.40,
    containment_threshold: float = 0.58,
) -> list[DetectedObject]:
    """Suppress duplicate same-object boxes while preserving distinct overlapping ingredients.

    `candidates` items are `(source_priority, DetectedObject)` where higher `source_priority`
    takes precedence when comparing detections from fused models.
    Different ingredient families are only merged when closely outlining the same physical
    object (`iou >= 0.44` and `area_ratio >= 0.45`), preventing genuine overlapping items
    such as green onions lying behind tomatoes from being discarded.
    """
    ordered = sorted(
        candidates,
        key=lambda item: (
            not item[1].is_uncertain,
            item[0],
            item[1].confidence,
        ),
        reverse=True,
    )
    kept: list[tuple[int, DetectedObject]] = []

    for prio, det in ordered:
        duplicate = False
        det_area = compute_box_area(det.bbox)
        det_fam = canonical_ingredient_family(det.name)
        for _k_prio, k_det in kept:
            iou, iom = compute_box_overlap(det.bbox, k_det.bbox)
            k_area = compute_box_area(k_det.bbox)
            area_ratio = min(det_area, k_area) / max(det_area, k_area)
            same_family = canonical_ingredient_family(k_det.name) == det_fam
            if same_family:
                if iou >= iou_threshold or (iom >= containment_threshold and area_ratio >= 0.40):
                    duplicate = True
                    break
            elif iou >= max(0.44, iou_threshold) and area_ratio >= 0.45:
                duplicate = True
                break
        if not duplicate:
            kept.append((prio, det))

    return [det for _, det in kept]


def review_floor(threshold: float) -> float:
    """Allow corroboration only within five points of the normal cutoff."""
    return max(0.60, threshold - 0.05)


def _independent_agreement(
    name: str,
    bbox: list[float],
    candidates: list[tuple[str, float, int, DetectedObject, bool]],
    threshold: float,
) -> bool:
    """Require two distinct detectors to localize and name the same item."""
    # A second pass of the same weights or a non-seeding auditor is not a vote.
    votes = []
    for tier, _, _, det, can_seed in candidates:
        if (
            not can_seed
            or not det.model_name
            or det.mapping_status != "supported"
            or det.name.casefold() != name.casefold()
            or det.confidence < max(0.55, threshold - 0.10)
            or compute_box_overlap(det.bbox, bbox)[0] < 0.60
        ):
            continue
        family = tier.removesuffix("_rare")
        for other_tier, other in votes:
            if (
                family != other_tier
                and det.model_name != other.model_name
                and max(det.confidence, other.confidence) >= review_floor(threshold)
                and compute_box_overlap(det.bbox, other.bbox)[0] >= 0.60
            ):
                return True
        votes.append((family, det))
    return False


def fuse_cross_model_detections(
    candidates: list[tuple[str, float, int, DetectedObject, bool]],
    *,
    uncertain_below_confidence: float = 0.65,
    iou_threshold: float = 0.40,
) -> list[DetectedObject]:
    """Resolve multi-model detections using class-aware clustering, conflict detection, and NMS.

    Each entry in `candidates` is `(tier_tag, model_weight, priority, DetectedObject, can_seed)`:
    - Models that can seed clusters establish candidate object boxes; non-seeding or low-conf
      conflict-auditor detections attach to existing overlapping single-object clusters to vote,
      refine sub-class specificity, tighten coarse bounds, or flag conflicting predictions as
      `is_uncertain=True` (`Needs Verification`).
    - Distinct overlapping ingredients (low `IoU` or different physical scale `area_ratio < 0.45`)
      are kept separate rather than blindly suppressed.
    """
    if not candidates:
        return []

    ordered = sorted(
        candidates,
        key=lambda item: (item[4], item[2], item[3].confidence * item[1]),
        reverse=True,
    )
    clusters: list[list[tuple[str, float, int, DetectedObject, bool]]] = []

    for cand in ordered:
        _tier, _wt, _prio, det, can_seed = cand
        det_area = compute_box_area(det.bbox)
        det_fam = canonical_ingredient_family(det.name)
        best_idx = -1
        best_iou = -1.0

        for idx, cluster in enumerate(clusters):
            anchor = cluster[0][3]
            anc_area = compute_box_area(anchor.bbox)
            iou, iom = compute_box_overlap(det.bbox, anchor.bbox)
            area_ratio = min(det_area, anc_area) / max(det_area, anc_area)

            same_fam = any(canonical_ingredient_family(c[3].name) == det_fam for c in cluster)
            if same_fam:
                if (iou >= iou_threshold or (iom >= 0.65 and area_ratio >= 0.42)) and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            elif iou >= max(0.42, iou_threshold) and area_ratio >= 0.45 and iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0:
            clusters[best_idx].append(cand)
        elif can_seed:
            clusters.append([cand])

    resolved: list[DetectedObject] = []
    for cluster in clusters:
        fam_scores: dict[str, float] = {}
        fam_members: dict[str, list[tuple[str, float, int, DetectedObject, bool]]] = {}
        per_model_fam_best: dict[tuple[str, str], float] = {}

        for tier, wt, prio, det, can_seed in cluster:
            fam = canonical_ingredient_family(det.name)
            score = det.confidence * wt + SPECIFICITY_BONUS.get(det.name.lower(), 0.0)
            prev = per_model_fam_best.get((tier, fam), 0.0)
            if score > prev:
                fam_scores[fam] = fam_scores.get(fam, 0.0) - prev + score
                per_model_fam_best[(tier, fam)] = score
            fam_members.setdefault(fam, []).append((tier, wt, prio, det, can_seed))

        ranked = sorted(fam_scores.items(), key=lambda kv: kv[1], reverse=True)
        win_fam = ranked[0][0]
        win_cands = fam_members[win_fam]
        if not any(c[4] for c in win_cands):
            for cfam, _ in ranked:
                if any(c[4] for c in fam_members[cfam]):
                    win_fam = cfam
                    win_cands = fam_members[cfam]
                    break

        if win_fam == "tomato" and "bell pepper" in fam_members:
            pepper_cands = fam_members["bell pepper"]
            strong_ov_pepper = any(
                c[0] in {"T4", "T2", "T4_rare"}
                and canonical_ingredient_family(c[3].name) == "bell pepper"
                and c[3].confidence >= 0.45
                for c in pepper_cands
            )
            if strong_ov_pepper:
                win_fam = "bell pepper"
                win_cands = pepper_cands

        # Protect 63-class T2/T4 non-core produce classes from generic T1 12-class overwrite.
        core12 = {
            "apple", "banana", "tomato", "broccoli", "carrot", "orange",
            "onion", "potato", "egg", "cucumber", "cabbage", "bell pepper",
        }
        if win_fam in core12:
            spec_non12 = [
                (cfam, m)
                for cfam, m in fam_members.items()
                if cfam not in core12
                and any(
                    x[0] in {"T2", "T4", "T2_rare", "T4_rare"} and x[3].confidence >= 0.36
                    for x in m
                )
            ]
            if spec_non12:
                spec_non12.sort(key=lambda kv: max(x[3].confidence for x in kv[1]), reverse=True)
                win_fam, win_cands = spec_non12[0]

        win_cands_sorted = sorted(
            win_cands,
            key=lambda c: (
                c[4],
                SPECIFICITY_BONUS.get(c[3].name.lower(), 0.0) > 0 and c[3].confidence >= 0.36,
                c[3].confidence * c[1],
            ),
            reverse=True,
        )
        chosen_det = win_cands_sorted[0][3]

        # A strong family vote (e.g. pepper) cannot lend its score to a
        # more specific label (e.g. red bell pepper) from a different model.
        chosen_conf = chosen_det.confidence
        has_conflict = False
        weak_alternative = False
        alt_names: list[str] = []
        for sec_fam, _ in ranked:
            if sec_fam == win_fam:
                continue
            sec_top_conf = max(c[3].confidence for c in fam_members[sec_fam])
            is_known_pair = frozenset({win_fam, sec_fam}) in KNOWN_CONFUSION_FAMILIES
            if (
                sec_top_conf >= max(0.50, chosen_conf - 0.20)
                or (sec_top_conf >= 0.38 and chosen_conf < 0.85)
                or (sec_top_conf >= 0.34 and chosen_conf < 0.72)
                or (is_known_pair and sec_top_conf >= 0.36)
            ):
                # A lone, weak alternative can be outvoted. Preserve known
                # lookalikes, close calls and corroborated competing labels.
                weak_alternative = (
                    not has_conflict
                    and not is_known_pair
                    and len(fam_members[sec_fam]) == 1
                    and chosen_conf >= uncertain_below_confidence
                    and sec_top_conf < 0.45
                    and chosen_conf - sec_top_conf >= 0.25
                )
                has_conflict = True
                alt_names.append(fam_members[sec_fam][0][3].name)

        best_box = chosen_det.bbox
        best_area = compute_box_area(best_box)
        for tier, _wt, _prio, cdet, _can_seed in win_cands:
            if tier not in {"T4", "T2"}:
                continue
            c_area = compute_box_area(cdet.bbox)
            if c_area < best_area * 0.85:
                _, iom_in = compute_box_overlap(cdet.bbox, best_box)
                if iom_in >= 0.85 and cdet.confidence >= 0.40:
                    best_box = cdet.bbox
                    best_area = c_area

        agreed = _independent_agreement(
            chosen_det.name, best_box, win_cands, uncertain_below_confidence
        )
        if agreed and weak_alternative:
            has_conflict = False
            alt_names.clear()
        is_uncertain = (
            chosen_det.mapping_status != "supported"
            or has_conflict
            or (chosen_conf < uncertain_below_confidence and not agreed)
        )
        raw_lbl = (
            f"{chosen_det.name} (conflict: {', '.join(alt_names[:2])})"
            if alt_names
            else chosen_det.raw_label
        )
        resolved.append(
            DetectedObject(
                name=chosen_det.name,
                raw_label=raw_lbl,
                confidence=round(chosen_conf, 4),
                bbox=best_box,
                mapping_status=chosen_det.mapping_status,
                is_uncertain=is_uncertain,
                model_name=chosen_det.model_name,
            )
        )

    # Suppress duplicate same-family boxes and coarse wrapper boxes enclosing >=2 same-family items.
    resolved.sort(key=lambda d: (compute_box_area(d.bbox), -d.confidence))
    final_kept: list[DetectedObject] = []
    for cand in resolved:
        c_area = compute_box_area(cand.bbox)
        cand_fam = canonical_ingredient_family(cand.name)
        same_covered = 0
        dup_same = False
        for inner in final_kept:
            if canonical_ingredient_family(inner.name) != cand_fam:
                continue
            iou, iom = compute_box_overlap(cand.bbox, inner.bbox)
            inner_area = compute_box_area(inner.bbox)
            if iou >= iou_threshold or (iom >= 0.65 and inner_area >= c_area * 0.40):
                dup_same = True
                break
            if inner_area <= c_area * 0.65 and iom >= 0.60:
                same_covered += 1
        if dup_same or same_covered >= 2:
            continue
        final_kept.append(cand)

    return sorted(final_kept, key=lambda d: (not d.is_uncertain, d.confidence), reverse=True)


class ClassMappingConfig:
    """Loads and applies configurable YOLO-to-ingredient class mappings."""

    def __init__(self, mapping_path: Path) -> None:
        self.mapping_path = mapping_path
        self.supported_classes: dict[str, dict] = {}
        self.uncertain_classes: dict[str, dict] = {}
        self.ignored_classes: set[str] = set()
        self.fridge_specialist_classes: set[str] = set()
        self.load()

    def load(self) -> None:
        if not self.mapping_path.is_file():
            logger.warning("Class mapping file not found at %s", self.mapping_path)
            return
        data = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        self.supported_classes = {
            k.strip().lower(): v for k, v in data.get("supported_classes", {}).items()
        }
        self.uncertain_classes = {
            k.strip().lower(): v for k, v in data.get("uncertain_container_classes", {}).items()
        }
        self.ignored_classes = {item.strip().lower() for item in data.get("ignored_classes", [])}
        self.fridge_specialist_classes = {
            item.strip().lower() for item in data.get("fridge_specialist_classes", [])
        }

    def is_fridge_specialist(self, raw_label: str) -> bool:
        return raw_label.strip().lower() in self.fridge_specialist_classes

    def map_label(
        self,
        *,
        raw_label: str,
        confidence: float,
        default_threshold: float,
        respect_class_floor: bool = True,
    ) -> tuple[str, str, bool] | tuple[None, str, bool]:
        """Map a raw model label to `(ingredient_name, mapping_status, is_uncertain)`."""
        normalized = raw_label.strip().lower()
        if normalized in self.supported_classes:
            cfg = self.supported_classes[normalized]
            floor = float(cfg.get("min_confidence", default_threshold))
            min_conf = max(default_threshold, floor) if respect_class_floor else default_threshold
            if confidence < min_conf:
                return None, "below_threshold", True
            return str(cfg["ingredient_name"]), "supported", False

        if normalized in self.uncertain_classes:
            cfg = self.uncertain_classes[normalized]
            floor = float(cfg.get("min_confidence", default_threshold))
            min_conf = max(default_threshold, floor) if respect_class_floor else default_threshold
            if confidence < min_conf:
                return None, "below_threshold", True
            return str(cfg["suggested_name"]), "uncertain", True

        if normalized in self.ignored_classes:
            return None, "ignored", False

        return None, "unsupported", True


class BaseIngredientDetector(ABC):
    """Clean interface allowing food-specific YOLOv8 models to be swapped cleanly."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if model weights are initialized in memory."""

    @abstractmethod
    def load_model(self) -> None:
        """Load model weights once into memory."""

    def unload_model(self) -> None:
        """Release model weights from GPU/CPU memory when supported."""
        return

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        conf_threshold: float | None = None,
    ) -> DetectionResult:
        """Run detection on `image_bgr` and scale coordinates to target image dimensions."""


_T1_HIGH_VALUE_CLASSES: set[str] = {
    "egg",
    "cabbage",
    "capsicum",
    "carrot",
    "cucumber",
    "orange",
}
_T3_ALLOWED_RAW: set[str] = {
    "egg",
    "milk",
    "butter",
    "cheese",
    "chicken",
    "meat",
    "bread",
    "fresh cream",
    "shrimp",
    "chocolate",
    "green leaves",
    "green chilly",
    "cabbage",
    "ginger",
    "brinjal",
    "corn",
}
_COCO_FOOD_CONTAINERS: set[str] = {"bottle", "bowl"}
_T4_RARE_OPEN_VOCAB: set[str] = {
    "pomegranate",
    "red cabbage",
    "beetroot",
    "radish",
    "grapefruit",
    "parsley",
    "kale",
    "leek",
    "parsnip",
    "milk carton",
    "milk bottle",
    "yogurt",
    "butter",
    "cheese",
    "paneer",
    "tofu",
    "raw chicken",
    "raw meat",
    "juice bottle",
    "ketchup bottle",
    "sauce bottle",
    "jar",
    "food container",
    "red bell pepper",
    "green bell pepper",
    "yellow bell pepper",
    "egg carton",
}


class YOLOv8IngredientDetector(BaseIngredientDetector):
    """Food-specific YOLOv8 detector with specialist fusion, NMS, and offline VLM verification."""

    def __init__(
        self,
        settings: Settings,
        *,
        local_vlm: "LocalVLMVerifier | None" = None,
        crop_classifier: "CropClassifier | None" = None,
    ) -> None:
        self.settings = settings
        self.local_vlm = local_vlm
        self.crop_classifier = crop_classifier
        self.model_path = settings.YOLO_MODEL_PATH
        self.fridge_model_path = settings.YOLO_FRIDGE_MODEL_PATH
        self.produce_model_path = settings.YOLO_PRODUCE_MODEL_PATH
        self.open_vocab_model_path = settings.YOLO_OPEN_VOCAB_MODEL_PATH
        self.open_vocab_pe_path = settings.YOLO_OPEN_VOCAB_PE_PATH
        self.coco_model_path = settings.YOLO_COCO_MODEL_PATH
        self.fallback_model_path = settings.ML_MODELS_DIR / "yolo" / "yolov8n.pt"
        self.class_mapping = ClassMappingConfig(settings.YOLO_CLASS_MAP_PATH)
        self._model = None
        self._produce_model = None
        self._fridge_model = None
        self._open_vocab_model = None
        self._coco_model = None
        self._loaded_model_name = ""
        self._produce_model_name = ""
        self._fridge_model_name = ""
        self._open_vocab_model_name = ""
        self._coco_model_name = ""
        self._primary_class_names: set[str] = set()
        self._device = "cpu"
        self._load_lock = Lock()
        self._infer_lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        """Load YOLOv8 model weights once in a thread-safe manner and warm up CPU kernel."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str((self.model_path.parent / ".ultralytics").resolve()),
            )
            import torch
            from ultralytics import YOLO

            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
            legacy_food_path = self.settings.ML_MODELS_DIR / "yolo" / "fruit_vegetable_yolov8m.pt"
            if self.model_path.is_file():
                active_path = self.model_path
            elif legacy_food_path.is_file():
                active_path = legacy_food_path
            else:
                active_path = self.fallback_model_path
            logger.info("Loading food YOLO model from %s on device=%s", active_path, self._device)
            self._model = YOLO(str(active_path))
            self._loaded_model_name = active_path.name
            self._primary_class_names = {
                str(n).strip().lower() for n in (self._model.names or {}).values()
            }

            # Load broader 63-class produce model for fruits, greens, herbs, and root vegetables.
            if (
                self.produce_model_path.is_file()
                and self.produce_model_path != active_path
                and active_path.name != "yolov8n.pt"
            ):
                logger.info("Loading 63-class produce YOLO model from %s", self.produce_model_path)
                self._produce_model = YOLO(str(self.produce_model_path))
                self._produce_model_name = self.produce_model_path.name

            # Load complementary non-produce smart-fridge specialist if present and distinct.
            if (
                self.fridge_model_path.is_file()
                and self.fridge_model_path != active_path
                and active_path.name != "yolov8n.pt"
            ):
                logger.info("Loading specialist fridge model from %s", self.fridge_model_path)
                self._fridge_model = YOLO(str(self.fridge_model_path))
                self._fridge_model_name = self.fridge_model_path.name

            # Load open-vocabulary YOLOE detector using precomputed offline food text embeddings.
            if (
                self.open_vocab_model_path.is_file()
                and self.open_vocab_pe_path.is_file()
                and active_path.name != "yolov8n.pt"
            ):
                try:
                    from ultralytics import YOLOE

                    ov_payload = torch.load(
                        str(self.open_vocab_pe_path),
                        map_location="cpu",
                        weights_only=True,
                    )
                    vocab = ov_payload.get("vocab")
                    pe = ov_payload.get("pe")
                    if isinstance(vocab, list) and pe is not None and len(vocab) > 0:
                        logger.info(
                            "Loading open-vocab YOLOE model from %s (%d classes)",
                            self.open_vocab_model_path,
                            len(vocab),
                        )
                        ov_model = YOLOE(str(self.open_vocab_model_path))
                        ov_model.set_classes(vocab, pe)
                        self._open_vocab_model = ov_model
                        self._open_vocab_model_name = self.open_vocab_model_path.name
                except (OSError, RuntimeError, ImportError, ValueError, KeyError) as exc:
                    logger.warning("Open-vocab YOLOE preload skipped: %s", exc)

            # Load lightweight COCO model strictly for bottles/bowls in pantry/door shelves.
            if self.coco_model_path.is_file() and active_path.name != "yolov8n.pt":
                try:
                    logger.info("Loading COCO bottle/container model from %s", self.coco_model_path)
                    self._coco_model = YOLO(str(self.coco_model_path))
                    self._coco_model_name = self.coco_model_path.name
                except (OSError, RuntimeError, ImportError, ValueError) as exc:
                    logger.warning("COCO anchor model preload skipped: %s", exc)

            # Warm up once on tiny tensor so the user's first scan incurs no cold-start delay.
            warmup_img = np.zeros((64, 64, 3), dtype=np.uint8)
            self._model.predict(source=warmup_img, conf=0.5, verbose=False, device=self._device)
            if self._produce_model is not None:
                self._produce_model.predict(
                    source=warmup_img, conf=0.5, verbose=False, device=self._device
                )
            if self._fridge_model is not None:
                self._fridge_model.predict(
                    source=warmup_img, conf=0.5, verbose=False, device=self._device
                )
            if self._open_vocab_model is not None:
                self._open_vocab_model.predict(
                    source=warmup_img, conf=0.35, verbose=False, device=self._device
                )
            if self._coco_model is not None:
                self._coco_model.predict(
                    source=warmup_img, conf=0.35, verbose=False, device=self._device
                )
            logger.info("Vision detector warmed up (%s)", self._loaded_model_name)

    def unload_model(self) -> None:
        """Release YOLO weights and clear CUDA cache safely."""
        with self._load_lock:
            self._model = None
            self._produce_model = None
            self._fridge_model = None
            self._open_vocab_model = None
            self._coco_model = None
            self._loaded_model_name = ""
            self._produce_model_name = ""
            self._fridge_model_name = ""
            self._open_vocab_model_name = ""
            self._coco_model_name = ""
            if self.crop_classifier is not None:
                self.crop_classifier.unload()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def _run_single_model_for_fusion(
        self,
        model,
        image_bgr: np.ndarray,
        *,
        tier_tag: str,
        model_weight: float,
        source_model_name: str,
        infer_gray: np.ndarray,
        raw_threshold: float,
        seed_threshold: float,
        scale_x: float,
        scale_y: float,
        max_orig_x: float,
        max_orig_y: float,
        priority: int,
        specialist_only: bool,
        extra_new_only: bool,
        respect_class_floor: bool = True,
        infer_imgsz: int = 640,
        allowed_raw_labels: set[str] | None = None,
    ) -> tuple[
        list[tuple[str, float, int, DetectedObject, bool]],
        list[UnsupportedDetectionSummary],
    ]:
        results = model.predict(
            source=image_bgr,
            imgsz=infer_imgsz,
            conf=raw_threshold,
            iou=max(0.45, self.settings.YOLO_NMS_IOU),
            agnostic_nms=False,
            device=self._device,
            verbose=False,
        )
        candidates: list[tuple[str, float, int, DetectedObject, bool]] = []
        unsupported: list[UnsupportedDetectionSummary] = []

        if not results:
            return candidates, unsupported

        result = results[0]
        names_map = result.names or {}
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return candidates, unsupported

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        for xyxy, cls_idx, conf in zip(xyxy_list, cls_list, conf_list, strict=True):
            raw_label = str(names_map.get(int(cls_idx), f"class_{int(cls_idx)}"))
            raw_norm = raw_label.strip().lower()
            if allowed_raw_labels is not None and raw_norm not in allowed_raw_labels:
                continue
            is_specialist_cls = self.class_mapping.is_fridge_specialist(raw_label)

            confidence = round(float(conf), 4)
            mapped_name, status, mapped_uncertain = self.class_mapping.map_label(
                raw_label=raw_label,
                confidence=confidence,
                default_threshold=raw_threshold,
                respect_class_floor=False if raw_threshold < seed_threshold else respect_class_floor,
            )

            if mapped_name is None:
                if status == "unsupported":
                    unsupported.append(
                        UnsupportedDetectionSummary(
                            raw_label=raw_label,
                            confidence=confidence,
                            reason="Class is not in configured food ingredient mapping.",
                        )
                    )
                continue

            if specialist_only and not is_specialist_cls:
                continue

            can_seed = confidence >= seed_threshold
            if can_seed and respect_class_floor:
                seed_mapped, _, _ = self.class_mapping.map_label(
                    raw_label=raw_label,
                    confidence=confidence,
                    default_threshold=seed_threshold,
                    respect_class_floor=True,
                )
                can_seed = seed_mapped is not None

            if specialist_only and (
                not is_specialist_cls
                or (raw_norm in self._primary_class_names and raw_norm != "egg")
            ):
                can_seed = False

            if extra_new_only and mapped_name.strip().lower() in self._primary_class_names:
                can_seed = False

            x_min = max(0.0, min(max_orig_x, float(xyxy[0]) * scale_x))
            y_min = max(0.0, min(max_orig_y, float(xyxy[1]) * scale_y))
            x_max = max(0.0, min(max_orig_x, float(xyxy[2]) * scale_x))
            y_max = max(0.0, min(max_orig_y, float(xyxy[3]) * scale_y))
            bw = x_max - x_min
            bh = y_max - y_min
            if bw < 14.0 or bh < 14.0:
                continue
            # Reject tiny border sliver false positives clipped along top image frame.
            if max_orig_y > 120.0 and y_min <= 1.5 and bh < max(18.0, max_orig_y * 0.055):
                continue
            # Reject textureless uniform background regions (empty walls / flat canvases).
            rx1 = max(0, int(xyxy[0]))
            ry1 = max(0, int(xyxy[1]))
            rx2 = min(infer_gray.shape[1], int(xyxy[2]))
            ry2 = min(infer_gray.shape[0], int(xyxy[3]))
            if rx2 <= rx1 or ry2 <= ry1 or float(infer_gray[ry1:ry2, rx1:rx2].std()) < 4.5:
                continue

            is_uncertain = (
                mapped_uncertain
                or (confidence < self.settings.YOLO_UNCERTAIN_BELOW_CONFIDENCE)
            )
            candidates.append(
                (
                    tier_tag,
                    model_weight,
                    priority,
                    DetectedObject(
                        name=mapped_name,
                        raw_label=raw_label,
                        confidence=confidence,
                        bbox=[
                            round(x_min, 2),
                            round(y_min, 2),
                            round(x_max, 2),
                            round(y_max, 2),
                        ],
                        mapping_status=status,
                        is_uncertain=is_uncertain,
                        model_name=source_model_name,
                    ),
                    can_seed,
                )
            )

        return candidates, unsupported

    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        conf_threshold: float | None = None,
    ) -> DetectionResult:
        """Run food YOLO inference with strict NMS, border filtering, and uncertainty flagging."""
        threshold = (
            conf_threshold
            if conf_threshold is not None
            else self.settings.YOLO_CONFIDENCE_THRESHOLD
        )
        infer_h, infer_w = image_bgr.shape[:2]
        max_orig_x = infer_w * scale_x
        max_orig_y = infer_h * scale_y

        infer_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if float(infer_gray.std()) < 3.5:
            return DetectionResult(
                detections=[],
                unsupported_detections=[],
                detection_ms=0.0,
                model_name=self._loaded_model_name or self.model_path.name,
            )

        # Reject featureless frames before loading any detector weights.
        if not self.is_loaded:
            self.load_model()

        start = time.perf_counter()
        all_candidates: list[tuple[str, float, int, DetectedObject, bool]] = []
        all_unsupported: list[UnsupportedDetectionSummary] = []
        audit_floor = min(0.32, threshold)
        # Use 960px on GPU for larger/multi-shelf fridge photos while keeping 640px for small images/CPU.
        is_cuda = self._device != "cpu"
        aspect = max(infer_w / max(1, infer_h), infer_h / max(1, infer_w))
        dense_imgsz = 960 if (is_cuda and (max(infer_h, infer_w) >= 680 or aspect >= 1.45)) else 640

        with self._infer_lock:
            assert self._model is not None
            try:
                cands, unsup = self._run_single_model_for_fusion(
                    self._model,
                    image_bgr,
                    tier_tag="T1",
                    model_weight=0.96,
                    source_model_name=self._loaded_model_name or self.model_path.name,
                    infer_gray=infer_gray,
                    raw_threshold=threshold,
                    seed_threshold=max(threshold, 0.52),
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_orig_x=max_orig_x,
                    max_orig_y=max_orig_y,
                    priority=2,
                    specialist_only=False,
                    extra_new_only=False,
                    infer_imgsz=dense_imgsz,
                    allowed_raw_labels=(
                        _T1_HIGH_VALUE_CLASSES if self._produce_model is not None else None
                    ),
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self._device != "cpu":
                    logger.warning("CUDA OOM during detection; clearing cache and falling back to CPU.")
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self._device = "cpu"
                    dense_imgsz = 640
                    cands, unsup = self._run_single_model_for_fusion(
                        self._model,
                        image_bgr,
                        tier_tag="T1",
                        model_weight=0.96,
                        source_model_name=self._loaded_model_name or self.model_path.name,
                        infer_gray=infer_gray,
                        raw_threshold=threshold,
                        seed_threshold=threshold,
                        scale_x=scale_x,
                        scale_y=scale_y,
                        max_orig_x=max_orig_x,
                        max_orig_y=max_orig_y,
                        priority=2,
                        specialist_only=False,
                        extra_new_only=False,
                        infer_imgsz=640,
                    )
                else:
                    raise
            all_candidates.extend(cands)
            all_unsupported.extend(unsup)

            if self._produce_model is not None:
                produce_seed = max(0.45, threshold - 0.05)
                p_cands, _ = self._run_single_model_for_fusion(
                    self._produce_model,
                    image_bgr,
                    tier_tag="T2",
                    model_weight=1.08,
                    source_model_name=self._produce_model_name or self.produce_model_path.name,
                    infer_gray=infer_gray,
                    raw_threshold=min(produce_seed, 0.36),
                    seed_threshold=produce_seed,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_orig_x=max_orig_x,
                    max_orig_y=max_orig_y,
                    priority=3,
                    specialist_only=False,
                    extra_new_only=False,
                    infer_imgsz=dense_imgsz,
                )
                for _tg, _wt, _pr, pobj, _cs in p_cands:
                    low_fam = canonical_ingredient_family(pobj.name)
                    if pobj.confidence < produce_seed and low_fam in {"tomato", "apple", "strawberry", "banana"}:
                        continue
                    all_candidates.append((_tg if pobj.confidence >= produce_seed else "T2_rare", _wt, _pr, pobj, _cs))

            if self._fridge_model is not None:
                fridge_seed = max(0.42, threshold - 0.08)
                f_cands, _ = self._run_single_model_for_fusion(
                    self._fridge_model,
                    image_bgr,
                    tier_tag="T3",
                    model_weight=0.92,
                    source_model_name=self._fridge_model_name or self.fridge_model_path.name,
                    infer_gray=infer_gray,
                    raw_threshold=fridge_seed,
                    seed_threshold=fridge_seed,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_orig_x=max_orig_x,
                    max_orig_y=max_orig_y,
                    priority=2,
                    specialist_only=False,
                    extra_new_only=False,
                    respect_class_floor=False,
                    infer_imgsz=dense_imgsz,
                    allowed_raw_labels=_T3_ALLOWED_RAW,
                )
                for tg, wt, pr, fobj, _cs in f_cands:
                    raw_l = fobj.raw_label.strip().lower()
                    # Keep T3 dairy/egg/protein direct; mark T3 ambiguous produce Needs Verification for VLM
                    if raw_l in {"cabbage", "green chilly", "green leaves"}:
                        fobj.is_uncertain = True
                    all_candidates.append((tg, wt, pr, fobj, fobj.confidence >= fridge_seed))

            if self._coco_model is not None:
                coco_cands, _ = self._run_single_model_for_fusion(
                    self._coco_model,
                    image_bgr,
                    tier_tag="COCO",
                    model_weight=0.90,
                    source_model_name=self._coco_model_name or self.coco_model_path.name,
                    infer_gray=infer_gray,
                    raw_threshold=0.30,
                    seed_threshold=0.30,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_orig_x=max_orig_x,
                    max_orig_y=max_orig_y,
                    priority=1,
                    specialist_only=False,
                    extra_new_only=False,
                    respect_class_floor=False,
                    infer_imgsz=dense_imgsz,
                    allowed_raw_labels=_COCO_FOOD_CONTAINERS,
                )
                for tg, wt, pr, cobj, _cs in coco_cands:
                    if cobj.raw_label.strip().lower() == "bowl" and cobj.confidence < 0.55:
                        continue
                    cobj.is_uncertain = True
                    all_candidates.append((tg, wt, pr, cobj, True))

            if self._open_vocab_model is not None:
                ov_seed = max(0.32, threshold - 0.18)
                ov_floor = min(0.24, audit_floor)
                ov_cands, _ = self._run_single_model_for_fusion(
                    self._open_vocab_model,
                    image_bgr,
                    tier_tag="T4",
                    model_weight=1.02,
                    source_model_name=self._open_vocab_model_name or self.open_vocab_model_path.name,
                    infer_gray=infer_gray,
                    raw_threshold=ov_floor,
                    seed_threshold=ov_seed,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_orig_x=max_orig_x,
                    max_orig_y=max_orig_y,
                    priority=2,
                    specialist_only=False,
                    extra_new_only=False,
                    respect_class_floor=False,
                    infer_imgsz=dense_imgsz,
                )
                for _tg, wt, pr, ovobj, can_s in ov_cands:
                    raw_ov = ovobj.raw_label.strip().lower()
                    if ovobj.confidence < ov_seed:
                        if raw_ov not in _T4_RARE_OPEN_VOCAB:
                            continue
                        # Rare open-vocab classes seed only when region isn't already covered
                        if any(
                            compute_box_overlap(ovobj.bbox, existing[3].bbox)[0] >= 0.40
                            for existing in all_candidates
                        ):
                            continue
                        all_candidates.append(("T4_rare", wt, pr, ovobj, True))
                    else:
                        all_candidates.append(("T4", wt, pr, ovobj, can_s))

        deduped = fuse_cross_model_detections(
            all_candidates,
            uncertain_below_confidence=self.settings.YOLO_UNCERTAIN_BELOW_CONFIDENCE,
            iou_threshold=min(0.40, self.settings.YOLO_NMS_IOU),
        )

        # Use one verifier per scan, preserving YOLO boxes and the baseline fusion rules.
        if self.crop_classifier is not None and deduped:
            deduped = self.crop_classifier.refine(
                image_bgr, deduped, scale_x=scale_x, scale_y=scale_y, device=self._device,
                uncertain_below_confidence=self.settings.YOLO_UNCERTAIN_BELOW_CONFIDENCE,
            )
        elif (
            self.local_vlm is not None
            and deduped
            and self.local_vlm.enabled
            and self.local_vlm.load_model()
        ):
            cand_meta: dict[int, tuple[str, list[str]]] = {}
            for idx_d, det_obj in enumerate(deduped):
                alts: list[str] = []
                best_tier = "T2"
                for tg, _wt, _pr, c_obj, _cs in all_candidates:
                    if compute_box_overlap(det_obj.bbox, c_obj.bbox)[0] >= 0.45:
                        alts.append(c_obj.raw_label)
                        if c_obj.model_name == det_obj.model_name and canonical_ingredient_family(
                            c_obj.name
                        ) == canonical_ingredient_family(det_obj.name):
                            best_tier = tg
                cand_meta[idx_d] = (best_tier, alts)

            # Build normalized payload list for LocalVLMVerifier using original pixel coords scaled cleanly to image_bgr
            inv_sx = 1.0 / max(1e-6, scale_x)
            inv_sy = 1.0 / max(1e-6, scale_y)
            vlm_items = [
                {
                    "name": d.name,
                    "raw_label": d.raw_label,
                    "confidence": d.confidence,
                    "bbox": [
                        d.bbox[0] * inv_sx,
                        d.bbox[1] * inv_sy,
                        d.bbox[2] * inv_sx,
                        d.bbox[3] * inv_sy,
                    ],
                    "tier": cand_meta[idx_d][0],
                    "conflict": "conflict:" in d.raw_label,
                    "alts": cand_meta[idx_d][1],
                    "mapping_status": d.mapping_status,
                    "is_uncertain": d.is_uncertain,
                }
                for idx_d, d in enumerate(deduped)
            ]

            def _map_canon(raw_text: str) -> str:
                mapped, _st, _u = self.class_mapping.map_label(
                    raw_label=raw_text,
                    confidence=0.90,
                    default_threshold=0.25,
                    respect_class_floor=False,
                )
                return mapped or raw_text.strip().lower()

            verified = self.local_vlm.verify_detections(
                image_bgr,
                vlm_items,
                normalize_fn=_map_canon,
            )
            re_cands: list[tuple[int, DetectedObject]] = []
            for d, v in zip(deduped, verified, strict=True):
                new_name = str(v["name"])
                new_raw = str(v["raw_label"])
                new_status = str(v.get("mapping_status", d.mapping_status))
                changed = new_name.casefold() != d.name.casefold()
                # Preserve the fusion decision. A local verifier must explicitly
                # agree with a supported, borderline prediction to clear review.
                agrees = (
                    bool(v.get("vlm_agrees"))
                    and d.is_uncertain
                    and d.confidence >= review_floor(self.settings.YOLO_UNCERTAIN_BELOW_CONFIDENCE)
                    and d.confidence < self.settings.YOLO_UNCERTAIN_BELOW_CONFIDENCE
                )
                new_unc = (
                    changed
                    or bool(v.get("conflict"))
                    or new_status != "supported"
                    or (bool(v.get("is_uncertain", d.is_uncertain)) and not agrees)
                )
                if new_name == "unknown food":
                    new_name = "Unknown / Unrecognized Food"
                    new_status = "unknown_food"
                    new_unc = True
                # Drop unverified low-conf rare proposals unless corroborated or VLM-confirmed
                if (
                    str(v.get("tier", "")) in {"T2_rare", "T4_rare"}
                    and not bool(v.get("vlm_verified", False))
                    and len(set(v.get("alts", []))) <= 1
                ):
                    continue
                re_cands.append(
                    (
                        2 if not new_unc else 1,
                        DetectedObject(
                            name=new_name,
                            raw_label=new_raw,
                            confidence=d.confidence,
                            bbox=d.bbox,
                            mapping_status=new_status,
                            is_uncertain=new_unc,
                            model_name="SmolVLM" if changed else d.model_name,
                        ),
                    )
                )
            deduped = deduplicate_detections(
                re_cands,
                iou_threshold=min(0.40, self.settings.YOLO_NMS_IOU),
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return DetectionResult(
            detections=deduped,
            unsupported_detections=all_unsupported,
            detection_ms=elapsed_ms,
            model_name=self._loaded_model_name or self.model_path.name,
        )
