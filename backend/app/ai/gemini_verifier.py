"""Secondary Google Gemini Vision analysis and verification service.

YOLOv8 remains the primary fast local detector. When configured via `GEMINI_API_KEY`
inside `backend/.env`, Gemini Vision inspects uncertain detections and identifies
missed refrigerator ingredients while strictly grounding coordinates and never
fabricating unseen items or bounding boxes. When unavailable or offline, scans
degrade gracefully to local YOLOv8 without interruption.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import httpx
import numpy as np

from app.ai.yolo_detector import (
    DetectedObject,
    canonical_ingredient_family,
    compute_box_area,
    compute_box_overlap,
)
from app.core.config import Settings

logger = logging.getLogger(__name__)

_GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
_STOP_MODIFIERS = {
    "a",
    "an",
    "the",
    "of",
    "fresh",
    "raw",
    "organic",
    "whole",
    "ripe",
    "sliced",
    "diced",
    "chopped",
    "large",
    "small",
    "medium",
    "bottle",
    "jar",
    "carton",
    "pack",
    "container",
}

_REJECTED_NON_FOOD = {
    "food",
    "ingredient",
    "ingredients",
    "refrigerator",
    "fridge",
    "shelf",
    "drawer",
    "container",
    "plate",
    "bowl",
    "tray",
    "dish",
    "cup",
    "glass",
    "bottle",
    "jar",
    "carton",
    "box",
    "bag",
    "package",
    "packaging",
    "plastic",
    "wrapper",
    "lid",
    "unknown",
    "uncertain",
    "none",
    "nothing",
    "empty",
    "not food",
    "refrigerator food ingredient",
    "refrigerator food ingredients",
}

_CANONICAL_ALIASES: dict[str, str] = {
    "eggs": "egg",
    "tomatoes": "tomato",
    "cherry tomatoes": "cherry tomato",
    "apples": "apple",
    "green apple": "apple",
    "red apple": "apple",
    "bananas": "banana",
    "oranges": "orange",
    "mandarin orange": "orange",
    "clementine": "orange",
    "carrots": "carrot",
    "potatoes": "potato",
    "onions": "onion",
    "red onions": "red onion",
    "lemons": "lemon",
    "limes": "lime",
    "cucumbers": "cucumber",
    "strawberries": "strawberry",
    "blueberries": "blueberry",
    "raspberries": "raspberry",
    "blackberries": "blackberry",
    "mushrooms": "mushroom",
    "peppers": "bell pepper",
    "capsicum": "bell pepper",
    "bell peppers": "bell pepper",
    "red peppers": "red bell pepper",
    "red bell peppers": "red bell pepper",
    "red pepper": "red bell pepper",
    "yellow peppers": "yellow bell pepper",
    "yellow bell peppers": "yellow bell pepper",
    "yellow pepper": "yellow bell pepper",
    "green peppers": "green bell pepper",
    "green bell peppers": "green bell pepper",
    "green pepper": "green bell pepper",
    "orange peppers": "orange bell pepper",
    "orange bell peppers": "orange bell pepper",
    "orange pepper": "orange bell pepper",
    "avocados": "avocado",
    "zucchinis": "zucchini",
    "eggplants": "eggplant",
    "aubergine": "eggplant",
    "brinjal": "eggplant",
    "beets": "beetroot",
    "beet": "beetroot",
    "beetroots": "beetroot",
    "scallion": "green onion",
    "scallions": "green onion",
    "spring onion": "green onion",
    "spring onions": "green onion",
    "green onions": "green onion",
    "coriander": "cilantro",
    "coriander leaves": "cilantro",
    "green chilies": "green chili",
    "green chilly": "green chili",
    "radishes": "radish",
    "leeks": "leek",
    "olives": "olive",
    "pickles": "pickle",
    "pickles jar": "pickle",
    "milk carton": "milk",
    "milk bottle": "milk",
    "milk jug": "milk",
    "yogurt cup": "yogurt",
    "plain yogurt": "yogurt",
    "greek yogurt": "yogurt",
    "curd": "yogurt",
    "ketchup bottle": "ketchup",
    "mustard bottle": "mustard",
    "mayonnaise jar": "mayonnaise",
    "sauce bottle": "sauce",
    "juice bottle": "juice",
    "juice carton": "juice",
    "orange jelly": "orange jam",
    "jelly": "jam",
    "jam jar": "jam",
    "cheese block": "cheese",
    "cream cheese": "cheese",
    "butter stick": "butter",
    "bread loaf": "bread",
    "chicken breast": "chicken",
    "fish fillet": "fish",
    "green beans": "green bean",
    "baby spinach": "spinach",
    "romaine lettuce": "lettuce",
    "iceberg lettuce": "lettuce",
    "red leaf lettuce": "lettuce",
    "green cabbage": "cabbage",
}

_SCAN_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "verified_uncertain": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "is_food": {"type": "BOOLEAN"},
                    "ingredient_name": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "needs_verification": {"type": "BOOLEAN"},
                    "box_2d": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                        "nullable": True,
                    },
                },
                "required": [
                    "id",
                    "is_food",
                    "ingredient_name",
                    "confidence",
                    "needs_verification",
                ],
            },
        },
        "missed_ingredients": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "needs_verification": {"type": "BOOLEAN"},
                    "box_2d": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                        "nullable": True,
                    },
                },
                "required": ["name", "confidence", "needs_verification"],
            },
        },
    },
    "required": ["verified_uncertain", "missed_ingredients"],
}

_CROP_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "is_food": {"type": "BOOLEAN"},
        "ingredient_name": {"type": "STRING"},
        "confidence": {"type": "NUMBER"},
        "needs_verification": {"type": "BOOLEAN"},
    },
    "required": ["is_food", "ingredient_name", "confidence", "needs_verification"],
}


def normalize_ingredient_name(raw_name: str | None) -> str | None:
    """Normalize a Gemini label into a concise singular ingredient name or None."""
    cleaned = _NON_ALPHA_RE.sub(" ", (raw_name or "").strip().lower())
    words = [w for w in cleaned.split() if w not in _STOP_MODIFIERS]
    if not words:
        return None
    if any(w in {"refrigerator", "fridge", "shelf", "drawer", "uncertain", "unknown", "empty", "nothing", "packaging", "plastic"} for w in words):
        return None
    phrase = " ".join(words[:3])
    if phrase in _REJECTED_NON_FOOD:
        return None
    canonical = _CANONICAL_ALIASES.get(phrase, phrase)
    if canonical in _REJECTED_NON_FOOD:
        return None
    return canonical


def are_same_ingredient_family(name_a: str, name_b: str) -> bool:
    """Return True if two ingredient labels refer to the same ingredient family."""
    a = canonical_ingredient_family(normalize_ingredient_name(name_a) or name_a)
    b = canonical_ingredient_family(normalize_ingredient_name(name_b) or name_b)
    if not a or not b:
        return False
    if a == b:
        return True
    return bool(a.endswith(f" {b}") or b.endswith(f" {a}"))


def validate_normalized_box_2d(
    box_2d: Any,
    *,
    orig_width: int,
    orig_height: int,
    infer_bgr: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> list[float] | None:
    """Validate normalized Gemini `[ymin, xmin, ymax, xmax]` (0-1000) without fabricating boxes."""
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    except (TypeError, ValueError):
        return None

    if any(not np.isfinite(v) for v in (ymin, xmin, ymax, xmax)):
        return None
    if xmin < 0.0 or ymin < 0.0 or xmax > 1000.0 or ymax > 1000.0:
        return None
    if (xmax - xmin) < 25.0 or (ymax - ymin) < 25.0:
        return None
    if (xmax - xmin) >= 920.0 and (ymax - ymin) >= 920.0:
        return None

    x1 = round(max(0.0, min(float(orig_width), (xmin / 1000.0) * orig_width)), 2)
    y1 = round(max(0.0, min(float(orig_height), (ymin / 1000.0) * orig_height)), 2)
    x2 = round(max(0.0, min(float(orig_width), (xmax / 1000.0) * orig_width)), 2)
    y2 = round(max(0.0, min(float(orig_height), (ymax / 1000.0) * orig_height)), 2)

    if (x2 - x1) < 16.0 or (y2 - y1) < 16.0:
        return None

    # Confirm actual visual texture exists inside the proposed box in inference image space.
    ih, iw = infer_bgr.shape[:2]
    rx1 = max(0, min(iw, int(x1 / max(scale_x, 1e-6))))
    ry1 = max(0, min(ih, int(y1 / max(scale_y, 1e-6))))
    rx2 = max(0, min(iw, int(x2 / max(scale_x, 1e-6))))
    ry2 = max(0, min(ih, int(y2 / max(scale_y, 1e-6))))
    if rx2 <= rx1 or ry2 <= ry1:
        return None

    roi_gray = cv2.cvtColor(infer_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    if float(roi_gray.std()) < 4.5:
        return None

    return [x1, y1, x2, y2]


@dataclass(slots=True)
class GeminiVerifiedBox:
    """Verification outcome produced by Gemini Vision for an uncertain YOLO box."""

    box_index: int
    is_food: bool
    ingredient_name: str | None
    raw_name: str
    confidence: float
    needs_verification: bool
    corrected_bbox: list[float] | None = None


@dataclass(slots=True)
class GeminiMissedIngredient:
    """Missed ingredient discovered by Gemini Vision, with optional grounded bbox."""

    name: str
    raw_name: str
    confidence: float
    needs_verification: bool
    bbox: list[float] | None


@dataclass(slots=True)
class GeminiScanAnalysis:
    """Structured result of secondary Gemini Vision inspection across a fridge scan."""

    available: bool
    model_name: str = ""
    analysis_ms: float = 0.0
    verified_uncertain: dict[int, GeminiVerifiedBox] = field(default_factory=dict)
    missed_ingredients: list[GeminiMissedIngredient] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class GeminiCropVerification:
    """Result of Gemini Vision inspecting a cropped ingredient region."""

    available: bool
    verified: bool
    ingredient_name: str | None
    raw_text: str
    confidence: float
    needs_verification: bool
    verification_ms: float
    model_name: str = ""


class GeminiVisionVerifier:
    """Async Google Gemini Vision client for verification and missed-ingredient discovery."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = bool(settings.GEMINI_VISION_ENABLED)
        self.api_key = (settings.GEMINI_API_KEY or "").strip()
        self.models = settings.gemini_models_priority_list
        self.timeout_seconds = float(settings.GEMINI_TIMEOUT_SECONDS)

    @property
    def is_configured(self) -> bool:
        """Return True when Gemini Vision is enabled and an API key is configured."""
        return bool(self.enabled and self.api_key)

    @property
    def primary_model_name(self) -> str:
        return self.models[0] if self.models else self.settings.GEMINI_VISION_MODEL

    @staticmethod
    def _encode_resized_jpeg_b64(image_bgr: np.ndarray, *, max_dim: int = 640) -> str:
        h, w = image_bgr.shape[:2]
        scale = max_dim / float(max(h, w))
        resized = (
            cv2.resize(
                image_bgr,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else image_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise ValueError("Failed to encode JPEG payload for Gemini Vision.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _thinking_config_for(model_name: str) -> dict[str, Any] | None:
        if "gemini-3" in model_name:
            return {"thinkingLevel": "MINIMAL"}
        if "gemini-2.5" in model_name:
            return {"thinkingBudget": 0}
        return None

    @staticmethod
    def _extract_json_payload(resp_json: dict[str, Any]) -> dict[str, Any]:
        candidates = resp_json.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini response returned zero candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise ValueError("Gemini candidate returned empty text.")
        return json.loads(text)

    async def _post_structured_request(
        self,
        *,
        prompt: str,
        image_b64: str,
        schema: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        """Call Gemini Vision API across ordered fallback models, failing safely."""
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        last_error: str | None = None

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for model_name in self.models[:3]:
                url = _GEMINI_ENDPOINT_TEMPLATE.format(model=model_name)
                gen_cfg: dict[str, Any] = {
                    "responseMimeType": "application/json",
                    "responseSchema": schema,
                    "temperature": 0.1,
                }
                thinking_cfg = self._thinking_config_for(model_name)
                if thinking_cfg is not None:
                    gen_cfg["thinkingConfig"] = thinking_cfg

                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": "image/jpeg", "data": image_b64}},
                            ]
                        }
                    ],
                    "generationConfig": gen_cfg,
                }
                try:
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code == 400 and "thinkingConfig" in gen_cfg:
                        # Retry once cleanly without model-specific thinking config.
                        gen_cfg.pop("thinkingConfig", None)
                        response = await client.post(url, headers=headers, json=payload)

                    if response.status_code == 200:
                        parsed = self._extract_json_payload(response.json())
                        return parsed, model_name, None

                    last_error = f"HTTP {response.status_code} from {model_name}"
                    logger.warning("Gemini Vision call returned %s", last_error)
                    if response.status_code in (401, 403):
                        break
                except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("Gemini Vision call error on %s: %s", model_name, last_error)

        return None, "", last_error

    async def analyze_scan_image(
        self,
        *,
        image_bgr: np.ndarray,
        orig_width: int,
        orig_height: int,
        scale_x: float,
        scale_y: float,
        known_detections: list[DetectedObject],
        uncertain_boxes: list[tuple[int, DetectedObject]],
    ) -> GeminiScanAnalysis:
        """Verify uncertain boxes and discover clearly visible missed ingredients."""
        if not self.is_configured:
            return GeminiScanAnalysis(available=False, error="Gemini API key not configured.")

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 3.5:
            return GeminiScanAnalysis(available=False, error="Blank or uniform image skipped.")

        start = time.perf_counter()
        image_b64 = self._encode_resized_jpeg_b64(image_bgr, max_dim=768)

        already_detected = sorted({d.name for d in known_detections if not d.is_uncertain})
        already_line = ", ".join(already_detected) if already_detected else "none"

        uncertain_lines: list[str] = []
        box_by_idx: dict[int, DetectedObject] = {}
        for idx, det in uncertain_boxes[:25]:
            box_by_idx[idx] = det
            ymin = round((det.bbox[1] / max(orig_height, 1)) * 1000.0)
            xmin = round((det.bbox[0] / max(orig_width, 1)) * 1000.0)
            ymax = round((det.bbox[3] / max(orig_height, 1)) * 1000.0)
            xmax = round((det.bbox[2] / max(orig_width, 1)) * 1000.0)
            status_tag = "NEEDS-VERIFY" if det.is_uncertain else "PROPOSED"
            conflict_note = f", note='{det.raw_label}'" if "(conflict:" in (det.raw_label or "") else ""
            uncertain_lines.append(
                f"- id={idx} [{status_tag}], label='{det.name}', conf={det.confidence:.2f}{conflict_note}, box_2d=[{ymin}, {xmin}, {ymax}, {xmax}]"
            )
        uncertain_block = "\n".join(uncertain_lines) if uncertain_lines else "none"

        prompt = (
            "You are a precision kitchen computer-vision assistant analyzing a refrigerator or food image.\n"
            f"Confirmed items (do not repeat in missed_ingredients): {already_line}.\n"
            "Localized candidate boxes to verify (normalized [ymin, xmin, ymax, xmax] 0-1000):\n"
            f"{uncertain_block}\n\n"
            "Tasks:\n"
            "1) In verified_uncertain: inspect the ACTUAL pixels inside EVERY listed box id (`PROPOSED` and `NEEDS-VERIFY` alike). Even high-confidence YOLO boxes can mistake similar shapes/colors (for example red bell pepper, red onion, or beetroot labeled as 'tomato', yellow pepper labeled as 'orange', or lettuce labeled as 'cabbage'). NEVER set is_food=false merely because the proposed label is wrong — keep is_food=true and output the true concise lowercase singular food name (e.g., 'red bell pepper', 'red onion', 'eggplant', 'beetroot', 'green onion', 'lettuce', 'cucumber', 'tomato', 'apple', 'orange', 'milk', 'yogurt', 'cheese', 'egg', 'ketchup'). Set is_food=false ONLY when the box covers empty shelf/container/wall background OR is a duplicate box covering the same single physical food item already covered by an earlier listed id. Optionally provide tightened box_2d=[ymin, xmin, ymax, xmax] if a box loosely covers multiple items; otherwise leave box_2d=null.\n"
            "2) In missed_ingredients: detect ALL clearly visible additional fruits, vegetables, leafy greens, herbs, eggs, dairy, cheeses, proteins/meats, breads, sauces/jars, and beverages missing from both verified boxes and confirmed items above (such as visible cabbage, lettuce, green onion, eggplant, cucumber, beetroot, or peppers). Return tight box_2d=[ymin, xmin, ymax, xmax] integers 0-1000 when visible (set box_2d=null only if location is ambiguous). NEVER invent unseen foods or fake boxes."
        )

        parsed, used_model, err = await self._post_structured_request(
            prompt=prompt,
            image_b64=image_b64,
            schema=_SCAN_RESPONSE_SCHEMA,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if parsed is None:
            return GeminiScanAnalysis(available=False, analysis_ms=elapsed_ms, error=err)

        verified_map: dict[int, GeminiVerifiedBox] = {}
        valid_ids = {idx for idx, _ in uncertain_boxes}
        for row in parsed.get("verified_uncertain", []):
            if not isinstance(row, dict):
                continue
            box_idx = row.get("id")
            if not isinstance(box_idx, int) or box_idx not in valid_ids:
                continue
            is_food = bool(row.get("is_food", True))
            raw_name = str(row.get("ingredient_name", "")).strip()
            norm_name = normalize_ingredient_name(raw_name)
            conf = min(1.0, max(0.0, float(row.get("confidence", 0.0))))
            needs_ver = bool(row.get("needs_verification", False)) or conf < 0.70
            if is_food and norm_name is None:
                continue
            corrected_bbox: list[float] | None = None
            raw_box_2d = row.get("box_2d")
            if is_food and raw_box_2d is not None and box_idx in box_by_idx:
                cand_box = validate_normalized_box_2d(
                    raw_box_2d,
                    orig_width=orig_width,
                    orig_height=orig_height,
                    infer_bgr=image_bgr,
                    scale_x=scale_x,
                    scale_y=scale_y,
                )
                if cand_box is not None:
                    _, iom_orig = compute_box_overlap(cand_box, box_by_idx[box_idx].bbox)
                    if iom_orig >= 0.45:
                        corrected_bbox = cand_box
            verified_map[box_idx] = GeminiVerifiedBox(
                box_index=box_idx,
                is_food=is_food,
                ingredient_name=norm_name,
                raw_name=raw_name or (norm_name or ""),
                confidence=round(conf, 4),
                needs_verification=needs_ver,
                corrected_bbox=corrected_bbox,
            )

        missed_items: list[GeminiMissedIngredient] = []
        min_conf = float(self.settings.YOLO_CONFIDENCE_THRESHOLD)
        for row in parsed.get("missed_ingredients", []):
            if not isinstance(row, dict):
                continue
            raw_name = str(row.get("name", "")).strip()
            norm_name = normalize_ingredient_name(raw_name)
            conf = min(1.0, max(0.0, float(row.get("confidence", 0.0))))
            if not norm_name or conf < min_conf:
                continue
            grounded_bbox = validate_normalized_box_2d(
                row.get("box_2d"),
                orig_width=orig_width,
                orig_height=orig_height,
                infer_bgr=image_bgr,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            needs_ver = (
                bool(row.get("needs_verification", False))
                or conf < 0.75
                or grounded_bbox is None
            )
            missed_items.append(
                GeminiMissedIngredient(
                    name=norm_name,
                    raw_name=raw_name,
                    confidence=round(conf, 4),
                    needs_verification=needs_ver,
                    bbox=grounded_bbox,
                )
            )

        return GeminiScanAnalysis(
            available=True,
            model_name=used_model,
            analysis_ms=elapsed_ms,
            verified_uncertain=verified_map,
            missed_ingredients=missed_items,
        )

    async def verify_crop(self, crop_bgr: np.ndarray) -> GeminiCropVerification:
        """Identify the main visible food ingredient or beverage inside a user-cropped box."""
        if not self.is_configured:
            return GeminiCropVerification(
                available=False,
                verified=False,
                ingredient_name=None,
                raw_text="",
                confidence=0.0,
                needs_verification=True,
                verification_ms=0.0,
            )

        start = time.perf_counter()
        image_b64 = self._encode_resized_jpeg_b64(crop_bgr, max_dim=512)
        prompt = (
            "Inspect this cropped refrigerator region and identify the main visible food "
            "ingredient or beverage (concise lowercase singular name, e.g., 'egg', 'milk', "
            "'orange juice', 'bell pepper', 'lettuce', 'butter'). "
            "If no edible ingredient is visible or it cannot be read reliably, set is_food=false "
            "or needs_verification=true. Never invent unseen items."
        )
        parsed, used_model, _ = await self._post_structured_request(
            prompt=prompt,
            image_b64=image_b64,
            schema=_CROP_RESPONSE_SCHEMA,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if parsed is None:
            return GeminiCropVerification(
                available=False,
                verified=False,
                ingredient_name=None,
                raw_text="",
                confidence=0.0,
                needs_verification=True,
                verification_ms=elapsed_ms,
            )

        is_food = bool(parsed.get("is_food", False))
        raw_name = str(parsed.get("ingredient_name", "")).strip()
        norm_name = normalize_ingredient_name(raw_name) if is_food else None
        conf = round(min(1.0, max(0.0, float(parsed.get("confidence", 0.0)))), 4)
        needs_ver = bool(parsed.get("needs_verification", False)) or conf < 0.75
        verified = bool(is_food and norm_name is not None and conf >= 0.45)

        return GeminiCropVerification(
            available=True,
            verified=verified,
            ingredient_name=norm_name,
            raw_text=raw_name,
            confidence=conf if verified else 0.0,
            needs_verification=needs_ver,
            verification_ms=elapsed_ms,
            model_name=used_model,
        )


def merge_missed_gemini_detections(
    *,
    existing_boxes: list[tuple[str, list[float] | None]],
    missed_items: list[GeminiMissedIngredient],
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.72,
) -> list[GeminiMissedIngredient]:
    """Filter Gemini missed detections to eliminate overlap duplicates and redundant names."""
    kept: list[GeminiMissedIngredient] = []
    tracked_boxes = list(existing_boxes)

    # Sort highest-confidence & localized items first so clean boxes win dedup cleanly.
    ordered = sorted(
        missed_items,
        key=lambda item: (item.bbox is not None, not item.needs_verification, item.confidence),
        reverse=True,
    )

    for candidate in ordered:
        if candidate.bbox is None:
            if any(
                are_same_ingredient_family(candidate.name, existing_name)
                for existing_name, _ in tracked_boxes
            ):
                continue
            kept.append(candidate)
            tracked_boxes.append((candidate.name, None))
            continue

        cand_area = compute_box_area(candidate.bbox)
        duplicate = False
        for existing_name, existing_bbox in tracked_boxes:
            if existing_bbox is None:
                continue
            iou, iom = compute_box_overlap(candidate.bbox, existing_bbox)
            exist_area = compute_box_area(existing_bbox)
            area_ratio = min(cand_area, exist_area) / max(cand_area, exist_area)
            same_family = are_same_ingredient_family(candidate.name, existing_name)
            if same_family:
                if iou >= min(0.38, iou_threshold) or (iom >= 0.62 and area_ratio >= 0.35):
                    duplicate = True
                    break
            elif iou >= max(0.55, iou_threshold) and area_ratio >= 0.48:
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)
            tracked_boxes.append((candidate.name, candidate.bbox))

    return kept
