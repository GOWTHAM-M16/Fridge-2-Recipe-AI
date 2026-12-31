"""Refrigerator scan orchestration: preprocessing, YOLOv8 detection, and scan retrieval."""

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.ai.gemini_verifier import (
    GeminiScanAnalysis,
    are_same_ingredient_family,
    merge_missed_gemini_detections,
)
from app.ai.image_processor import INFERENCE_MAX_DIMENSION, MIN_CROP_DIMENSION, ImageProcessor
from app.ai.registry import AIRegistry
from app.ai.yolo_detector import DetectedObject, compute_box_area, compute_box_overlap
from app.core.config import Settings
from app.core.exceptions import DomainValidationError, NotFoundError
from app.models.scan import DetectedIngredient, FridgeScan
from app.models.user import User
from app.repositories.feedback_repository import FeedbackRepository
from app.repositories.scan_repository import ScanRepository
from app.schemas.scan import (
    BoundingBox,
    CropDetectCandidateResponse,
    CropDetectRequest,
    CropDetectResponse,
    DetectedIngredientResponse,
    IngredientCreateRequest,
    IngredientUpdateRequest,
    ScanDetailResponse,
    UnsupportedDetectionResponse,
    VerifyUncertainResponse,
)
from app.services.user_service import UserService

logger = logging.getLogger(__name__)


def _sanitize_confidence(value: float) -> float:
    return max(0.0, min(1.0, round(float(value), 4)))


def _sanitize_bbox_coords(
    bbox: list[float] | tuple[float, float, float, float] | None,
    *,
    width: int,
    height: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    if bbox is None or len(bbox) != 4 or width <= 0 or height <= 0:
        return None, None, None, None
    x1 = max(0.0, min(float(width) - 1.0, float(bbox[0])))
    y1 = max(0.0, min(float(height) - 1.0, float(bbox[1])))
    x2 = max(x1 + 1.0, min(float(width), float(bbox[2])))
    y2 = max(y1 + 1.0, min(float(height), float(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None, None, None, None
    return round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)


class ScanService:
    """Orchestrates image validation, OpenCV preprocessing, YOLO inference, and DB persistence."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        ai_registry: AIRegistry,
    ) -> None:
        self.session = session
        self.settings = settings
        self.ai_registry = ai_registry
        self.scans = ScanRepository(session)
        self.feedback = FeedbackRepository(session)
        self.processor = ImageProcessor(settings)

    def _build_rows_from_detections(
        self,
        *,
        yolo_dets: list[DetectedObject],
        detection_model_fallback: str,
        gemini_analysis: GeminiScanAnalysis,
        width: int,
        height: int,
        existing_boxes: list[tuple[str, list[float] | None]] | None = None,
    ) -> tuple[list[DetectedIngredient], list[tuple[str, list[float] | None]]]:
        """Convert YOLO detections + optional Gemini corrections into deduped ORM rows."""
        ingredient_rows: list[DetectedIngredient] = []
        kept_boxes_for_dedup: list[tuple[str, list[float] | None]] = list(
            existing_boxes or []
        )

        for idx, det in enumerate(yolo_dets):
            verified = (
                gemini_analysis.verified_uncertain.get(idx)
                if gemini_analysis.available
                else None
            )
            active_bbox = det.bbox
            if verified is not None:
                if not verified.is_food:
                    continue
                final_name = verified.ingredient_name or det.name
                relabeled = (
                    final_name.strip().lower() != det.name.strip().lower()
                )
                if verified.corrected_bbox is not None:
                    active_bbox = verified.corrected_bbox
                final_raw = (
                    f"yolo:{det.raw_label}->gemini:{verified.raw_name}"
                    if relabeled or det.raw_label != det.name
                    else det.raw_label
                )
                final_conf = verified.confidence
                final_source = "gemini" if relabeled else "yolo"
                final_model = (
                    gemini_analysis.model_name
                    if relabeled
                    else f"{det.model_name or detection_model_fallback}+gemini"
                )[:80]
                final_uncertain = bool(
                    verified.needs_verification
                    or str(final_name).strip().lower().startswith("unknown")
                    or "unrecognized" in str(final_name).strip().lower()
                )
            else:
                final_name = det.name
                final_raw = det.raw_label
                final_conf = det.confidence
                final_source = "yolo"
                final_model = (det.model_name or detection_model_fallback)[:80]
                final_uncertain = bool(
                    det.is_uncertain
                    or str(final_name).strip().lower().startswith("unknown")
                    or "unrecognized" in str(final_name).strip().lower()
                )

            duplicate_after_relabel = False
            act_area = compute_box_area(active_bbox)
            for k_name, k_box in kept_boxes_for_dedup:
                if k_box is None:
                    continue
                iou, iom = compute_box_overlap(active_bbox, k_box)
                k_area = compute_box_area(k_box)
                area_ratio = min(act_area, k_area) / max(act_area, k_area)
                if are_same_ingredient_family(final_name, k_name):
                    if iou >= 0.40 or (iom >= 0.58 and area_ratio >= 0.40):
                        duplicate_after_relabel = True
                        break
                elif iou >= 0.52 and area_ratio >= 0.48:
                    duplicate_after_relabel = True
                    break
            if duplicate_after_relabel:
                continue

            x1, y1, x2, y2 = _sanitize_bbox_coords(
                active_bbox, width=width, height=height
            )
            ingredient_rows.append(
                DetectedIngredient(
                    name=final_name,
                    raw_label=final_raw[:120],
                    confidence=_sanitize_confidence(final_conf),
                    x_min=x1,
                    y_min=y1,
                    x_max=x2,
                    y_max=y2,
                    source=final_source,
                    detection_model=final_model,
                    is_confirmed=False,
                    is_uncertain=final_uncertain,
                    is_rejected=False,
                )
            )
            kept_boxes_for_dedup.append((final_name, active_bbox))

        if gemini_analysis.available and gemini_analysis.missed_ingredients:
            missed_merged = merge_missed_gemini_detections(
                existing_boxes=kept_boxes_for_dedup,
                missed_items=gemini_analysis.missed_ingredients,
                iou_threshold=self.settings.YOLO_NMS_IOU,
            )
            for missed in missed_merged:
                ingredient_rows.append(
                    DetectedIngredient(
                        name=missed.name,
                        raw_label=f"gemini:{missed.raw_name}",
                        confidence=_sanitize_confidence(missed.confidence),
                        x_min=missed.bbox[0] if missed.bbox else None,
                        y_min=missed.bbox[1] if missed.bbox else None,
                        x_max=missed.bbox[2] if missed.bbox else None,
                        y_max=missed.bbox[3] if missed.bbox else None,
                        source="gemini",
                        detection_model=gemini_analysis.model_name,
                        is_confirmed=False,
                        is_uncertain=missed.needs_verification,
                        is_rejected=False,
                    )
                )

        return ingredient_rows, kept_boxes_for_dedup

    def _build_scan_response(
        self,
        scan: FridgeScan,
        *,
        total_ms: float | None = None,
        gemini_ms: float | None = None,
        model_name: str | None = None,
        vision_provider: str = "yolov8",
        unsupported: list[UnsupportedDetectionResponse] | None = None,
    ) -> ScanDetailResponse:
        return ScanDetailResponse(
            id=scan.id,
            user_id=scan.user_id,
            image_filename=scan.image_filename,
            image_url=f"{self.settings.API_V1_PREFIX}/scans/{scan.id}/image",
            image_width=scan.image_width,
            image_height=scan.image_height,
            image_format=scan.image_format,
            preprocessing_ms=scan.preprocessing_ms,
            detection_ms=scan.detection_ms,
            gemini_ms=gemini_ms,
            total_ms=total_ms,
            status=scan.status,
            model_name=model_name,
            vision_provider=vision_provider,
            created_at=scan.created_at,
            ingredients=[
                DetectedIngredientResponse.model_validate(item) for item in scan.ingredients
            ],
            unsupported_detections=unsupported or [],
        )

    async def process_upload(self, *, user: User, raw_bytes: bytes) -> ScanDetailResponse:
        """Validate, run primary YOLOv8, assist with Gemini Vision when available, and persist."""
        api_start = time.perf_counter()

        prep = await run_in_threadpool(
            self.processor.validate_and_preprocess_upload,
            raw_bytes=raw_bytes,
            user_id=user.id,
        )

        try:
            async with self.ai_registry.vision_semaphore:
                detection_result = await run_in_threadpool(
                    self.ai_registry.detector.detect,
                    prep.inference_bgr,
                    scale_x=prep.scale_to_original_x,
                    scale_y=prep.scale_to_original_y,
                )

            yolo_dets = list(detection_result.detections)
            all_pairs = [(idx, det) for idx, det in enumerate(yolo_dets)]
            gemini_analysis = GeminiScanAnalysis(available=False)
            if (
                self.settings.GEMINI_AUTO_ANALYZE_ON_SCAN
                and self.ai_registry.gemini.is_configured
            ):
                async with self.ai_registry.gemini_semaphore:
                    gemini_analysis = await self.ai_registry.gemini.analyze_scan_image(
                        image_bgr=prep.inference_bgr,
                        orig_width=prep.width,
                        orig_height=prep.height,
                        scale_x=prep.scale_to_original_x,
                        scale_y=prep.scale_to_original_y,
                        known_detections=[],
                        uncertain_boxes=all_pairs,
                    )

            ingredient_rows, _ = self._build_rows_from_detections(
                yolo_dets=yolo_dets,
                detection_model_fallback=detection_result.model_name,
                gemini_analysis=gemini_analysis,
                width=prep.width,
                height=prep.height,
            )

            scan_row = FridgeScan(
                user_id=user.id,
                image_filename=prep.stored_filename,
                image_width=prep.width,
                image_height=prep.height,
                image_format=prep.image_format,
                preprocessing_ms=prep.preprocessing_ms,
                detection_ms=detection_result.detection_ms,
                status="processed",
            )
            saved_scan = self.scans.create_scan_with_ingredients(
                scan=scan_row,
                ingredients=ingredient_rows,
            )
        except Exception:
            if prep.stored_path.exists():
                prep.stored_path.unlink(missing_ok=True)
            raise

        total_ms = round((time.perf_counter() - api_start) * 1000.0, 2)
        vision_provider = "yolov8+gemini" if gemini_analysis.available else "yolov8"
        logger.info(
            "Processed scan_id=%s user_id=%s provider=%s detections=%d unsupported=%d "
            "preprocessing_ms=%.2f detection_ms=%.2f gemini_ms=%.2f total_ms=%.2f",
            saved_scan.id,
            user.id,
            vision_provider,
            len(saved_scan.ingredients),
            len(detection_result.unsupported_detections),
            prep.preprocessing_ms,
            detection_result.detection_ms,
            gemini_analysis.analysis_ms,
            total_ms,
        )
        unsupported_items = [
            UnsupportedDetectionResponse(
                raw_label=u.raw_label,
                confidence=u.confidence,
                reason=u.reason,
            )
            for u in detection_result.unsupported_detections
        ]
        return self._build_scan_response(
            saved_scan,
            total_ms=total_ms,
            gemini_ms=gemini_analysis.analysis_ms if gemini_analysis.available else None,
            model_name=detection_result.model_name,
            vision_provider=vision_provider,
            unsupported=unsupported_items,
        )

    def get_owned_scan_detail(self, *, user: User, scan_id: int) -> ScanDetailResponse:
        """Fetch scan details enforcing strict per-user ownership."""
        scan = self.scans.get_scan_with_ingredients(scan_id)
        if scan is None:
            raise NotFoundError("Scan not found.")
        UserService.assert_ownership(
            owner_user_id=scan.user_id,
            current_user_id=user.id,
            resource_name="scan",
        )
        return self._build_scan_response(scan)

    def get_owned_scan_image_path(self, *, user: User, scan_id: int) -> tuple[Path, str]:
        """Resolve a user-owned scan's stored image file path safely."""
        scan = self.scans.get_by_id(scan_id)
        if scan is None:
            raise NotFoundError("Scan not found.")
        UserService.assert_ownership(
            owner_user_id=scan.user_id,
            current_user_id=user.id,
            resource_name="scan",
        )
        path = self.processor.resolve_user_image_path(
            user_id=scan.user_id,
            stored_filename=scan.image_filename,
        )
        if not path.is_file():
            raise NotFoundError("Stored scan image file is missing.")
        media_type = f"image/{scan.image_format.lower()}"
        return path, media_type

    def _validate_bbox_against_scan(self, bbox: BoundingBox, scan: FridgeScan) -> None:
        """Reject out-of-image bounding boxes and invalid tiny crop dimensions."""
        if (
            bbox.x_min < 0
            or bbox.y_min < 0
            or bbox.x_max > scan.image_width
            or bbox.y_max > scan.image_height
        ):
            raise DomainValidationError(
                f"Bounding box exceeds scan image bounds ({scan.image_width}x{scan.image_height})."
            )
        if (bbox.x_max - bbox.x_min) < MIN_CROP_DIMENSION or (
            bbox.y_max - bbox.y_min
        ) < MIN_CROP_DIMENSION:
            raise DomainValidationError(
                f"Bounding box must be at least {MIN_CROP_DIMENSION}x{MIN_CROP_DIMENSION}px."
            )

    def _get_owned_scan_or_raise(self, *, user: User, scan_id: int) -> FridgeScan:
        scan = self.scans.get_scan_with_ingredients(scan_id)
        if scan is None:
            raise NotFoundError("Scan not found.")
        UserService.assert_ownership(
            owner_user_id=scan.user_id,
            current_user_id=user.id,
            resource_name="scan",
        )
        return scan

    async def detect_crop_region(
        self,
        *,
        user: User,
        scan_id: int,
        payload: CropDetectRequest,
    ) -> CropDetectResponse:
        """Crop original scan image with OpenCV and inspect the region via YOLOv8."""
        api_start = time.perf_counter()
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)
        self._validate_bbox_against_scan(payload.bbox, scan)

        image_path = self.processor.resolve_user_image_path(
            user_id=scan.user_id,
            stored_filename=scan.image_filename,
        )
        if not image_path.is_file():
            raise NotFoundError("Stored scan image file is missing.")

        target_ingredient: DetectedIngredient | None = None
        if payload.ingredient_id is not None:
            target_ingredient = self.scans.get_ingredient_by_id(payload.ingredient_id)
            if target_ingredient is None or target_ingredient.scan_id != scan.id:
                raise NotFoundError("Target ingredient bounding box not found in this scan.")

        crop_res = await run_in_threadpool(
            self.processor.crop_image_region,
            image_path=image_path,
            x_min=payload.bbox.x_min,
            y_min=payload.bbox.y_min,
            x_max=payload.bbox.x_max,
            y_max=payload.bbox.y_max,
        )

        crop_threshold = (
            payload.conf_threshold
            if payload.conf_threshold is not None
            else max(0.15, self.settings.YOLO_CONFIDENCE_THRESHOLD - 0.05)
        )
        async with self.ai_registry.vision_semaphore:
            det_res = await run_in_threadpool(
                self.ai_registry.detector.detect,
                crop_res.crop_bgr,
                scale_x=crop_res.scale_to_crop_x,
                scale_y=crop_res.scale_to_crop_y,
                conf_threshold=crop_threshold,
            )

        offset_x, offset_y, _, _ = crop_res.clamped_bbox
        candidates = sorted(
            [
                CropDetectCandidateResponse(
                    name=item.name,
                    raw_label=item.raw_label,
                    confidence=item.confidence,
                    bbox_in_original=[
                        round(min(scan.image_width, offset_x + item.bbox[0]), 2),
                        round(min(scan.image_height, offset_y + item.bbox[1]), 2),
                        round(min(scan.image_width, offset_x + item.bbox[2]), 2),
                        round(min(scan.image_height, offset_y + item.bbox[3]), 2),
                    ],
                    mapping_status=item.mapping_status,
                    is_uncertain=item.is_uncertain,
                )
                for item in det_res.detections
            ],
            key=lambda c: c.confidence,
            reverse=True,
        )

        top = candidates[0] if candidates else None

        local_vlm = getattr(self.ai_registry, "local_vlm", None)
        class_mapping = getattr(self.ai_registry.detector, "class_mapping", None)
        if local_vlm is not None and class_mapping is not None and getattr(local_vlm, "enabled", False):
            def _normalize_crop_label(raw_text: str) -> str:
                mapped, _st, _u = class_mapping.map_label(
                    raw_label=raw_text,
                    confidence=0.90,
                    default_threshold=0.25,
                    respect_class_floor=False,
                )
                return mapped or raw_text.strip().lower()

            async with self.ai_registry.vision_semaphore:
                vlm_name, vlm_raw, vlm_changed = await run_in_threadpool(
                    local_vlm.verify_single_crop,
                    crop_res.crop_bgr,
                    top.name if top is not None else "unknown food",
                    normalize_fn=_normalize_crop_label,
                )
            if vlm_changed and vlm_name:
                is_unknown = vlm_name.strip().lower() in {"unknown food", "unknown / unrecognized food"}
                canon_name = "Unknown / Unrecognized Food" if is_unknown else vlm_name
                vlm_status = "unknown_food" if is_unknown else "vlm_verified"
                # Preserve a proposal score for ranking only. A verifier-only
                # candidate has no underlying detector score.
                vlm_conf = top.confidence if top is not None else 0.0
                vlm_box = (
                    top.bbox_in_original
                    if top is not None
                    else list(crop_res.clamped_bbox)
                )
                vlm_candidate = CropDetectCandidateResponse(
                    name=canon_name,
                    raw_label=vlm_raw,
                    confidence=vlm_conf,
                    bbox_in_original=vlm_box,
                    mapping_status=vlm_status,
                    is_uncertain=True,
                )
                candidates = [c for c in candidates if c.name != vlm_candidate.name]
                candidates.insert(0, vlm_candidate)
                top = vlm_candidate

        if self.ai_registry.gemini.is_configured:
            async with self.ai_registry.gemini_semaphore:
                gemini_crop = await self.ai_registry.gemini.verify_crop(crop_res.crop_bgr)
            if gemini_crop.verified and gemini_crop.ingredient_name:
                gemini_candidate = CropDetectCandidateResponse(
                    name=gemini_crop.ingredient_name,
                    raw_label=gemini_crop.raw_text,
                    confidence=gemini_crop.confidence,
                    bbox_in_original=list(crop_res.clamped_bbox),
                    mapping_status="gemini_verified",
                    is_uncertain=gemini_crop.needs_verification,
                )
                candidates = [
                    c for c in candidates if c.name != gemini_candidate.name
                ]
                candidates.insert(0, gemini_candidate)
                top = gemini_candidate

        crop_model = f"crop:{det_res.model_name}"
        if top and top.mapping_status == "gemini_verified":
            crop_model = top.mapping_status
        elif top and top.mapping_status in {"vlm_verified", "unknown_food"}:
            crop_model = "SmolVLM"

        updated_ingredient_resp: DetectedIngredientResponse | None = None

        if target_ingredient is not None:
            sx1, sy1, sx2, sy2 = _sanitize_bbox_coords(
                [payload.bbox.x_min, payload.bbox.y_min, payload.bbox.x_max, payload.bbox.y_max],
                width=scan.image_width,
                height=scan.image_height,
            )
            target_ingredient.x_min = sx1
            target_ingredient.y_min = sy1
            target_ingredient.x_max = sx2
            target_ingredient.y_max = sy2
            if top is not None:
                target_ingredient.name = top.name
                target_ingredient.raw_label = top.raw_label[:120]
                target_ingredient.confidence = _sanitize_confidence(top.confidence)
                target_ingredient.source = (
                    "gemini" if top.mapping_status == "gemini_verified" else "crop"
                )
                target_ingredient.detection_model = crop_model
                target_ingredient.is_uncertain = top.is_uncertain
                target_ingredient.is_confirmed = False
                target_ingredient.is_rejected = False
            saved = self.scans.save_ingredient(target_ingredient)
            updated_ingredient_resp = DetectedIngredientResponse.model_validate(saved)
        elif top is not None:
            sx1, sy1, sx2, sy2 = _sanitize_bbox_coords(
                [payload.bbox.x_min, payload.bbox.y_min, payload.bbox.x_max, payload.bbox.y_max],
                width=scan.image_width,
                height=scan.image_height,
            )
            created = self.scans.add_ingredient(
                DetectedIngredient(
                    scan_id=scan.id,
                    name=top.name,
                    raw_label=top.raw_label[:120],
                    confidence=_sanitize_confidence(top.confidence),
                    x_min=sx1,
                    y_min=sy1,
                    x_max=sx2,
                    y_max=sy2,
                    source="gemini" if top.mapping_status == "gemini_verified" else "crop",
                    detection_model=crop_model,
                    is_confirmed=False,
                    is_uncertain=top.is_uncertain,
                    is_rejected=False,
                )
            )
            updated_ingredient_resp = DetectedIngredientResponse.model_validate(created)

        total_ms = round((time.perf_counter() - api_start) * 1000.0, 2)
        logger.info(
            "Crop detect scan_id=%s detected=%s candidates=%d preprocessing_ms=%.2f "
            "detection_ms=%.2f total_ms=%.2f",
            scan.id,
            top is not None,
            len(candidates),
            crop_res.preprocessing_ms,
            det_res.detection_ms,
            total_ms,
        )
        return CropDetectResponse(
            scan_id=scan.id,
            submitted_bbox=list(crop_res.clamped_bbox),
            crop_width=crop_res.crop_width,
            crop_height=crop_res.crop_height,
            preprocessing_ms=crop_res.preprocessing_ms,
            detection_ms=det_res.detection_ms,
            total_ms=total_ms,
            detected=top is not None,
            top_detection=top,
            candidates=candidates,
            updated_ingredient=updated_ingredient_resp,
        )

    def add_scan_ingredient(
        self,
        *,
        user: User,
        scan_id: int,
        payload: IngredientCreateRequest,
    ) -> DetectedIngredientResponse:
        """Add a manual or drawn-box ingredient to a user's scan."""
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)
        if payload.bbox is not None:
            self._validate_bbox_against_scan(payload.bbox, scan)

        row = DetectedIngredient(
            scan_id=scan.id,
            name=payload.name,
            raw_label=payload.name,
            confidence=payload.confidence,
            x_min=payload.bbox.x_min if payload.bbox else None,
            y_min=payload.bbox.y_min if payload.bbox else None,
            x_max=payload.bbox.x_max if payload.bbox else None,
            y_max=payload.bbox.y_max if payload.bbox else None,
            source=payload.source,
            detection_model=payload.detection_model or payload.source,
            is_confirmed=False if payload.is_rejected else payload.is_confirmed,
            is_uncertain=False if payload.is_rejected else payload.is_uncertain,
            is_rejected=payload.is_rejected,
            quantity=payload.quantity,
            unit=payload.unit,
        )
        saved = self.scans.add_ingredient(row)
        self.feedback.record_correction(
            settings=self.settings,
            scan=scan,
            feedback_action="rejected" if saved.is_rejected else "manual_added",
            original_label=None,
            corrected_label=None if saved.is_rejected else saved.name,
            confidence=saved.confidence,
            detection_source=saved.source,
            detection_model=saved.detection_model,
            bbox=(saved.x_min, saved.y_min, saved.x_max, saved.y_max),
            verification_status=saved.verification_status,
        )
        return DetectedIngredientResponse.model_validate(saved)

    def update_scan_ingredient(
        self,
        *,
        user: User,
        scan_id: int,
        ingredient_id: int,
        payload: IngredientUpdateRequest,
    ) -> DetectedIngredientResponse:
        """Update an ingredient's name, bbox, confirmation/rejection state, or quantity."""
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)
        ingredient = self.scans.get_ingredient_by_id(ingredient_id)
        if ingredient is None or ingredient.scan_id != scan.id:
            raise NotFoundError("Ingredient not found in this scan.")

        prev_name = ingredient.name
        prev_raw = ingredient.raw_label or ingredient.name
        prev_rejected = bool(ingredient.is_rejected)
        prev_confirmed = bool(ingredient.is_confirmed)
        prev_bbox = (ingredient.x_min, ingredient.y_min, ingredient.x_max, ingredient.y_max)

        fields = payload.model_fields_set
        previous_source = ingredient.source
        if "name" in fields and payload.name is not None:
            if payload.name.strip().casefold() != ingredient.name.strip().casefold():
                ingredient.source = "manual"
            ingredient.name = payload.name
        if "bbox" in fields and payload.bbox is not None:
            self._validate_bbox_against_scan(payload.bbox, scan)
            ingredient.x_min = payload.bbox.x_min
            ingredient.y_min = payload.bbox.y_min
            ingredient.x_max = payload.bbox.x_max
            ingredient.y_max = payload.bbox.y_max

        if "verification_status" in fields and payload.verification_status is not None:
            vs = payload.verification_status
            if vs == "Rejected":
                ingredient.is_rejected = True
                ingredient.is_confirmed = False
                ingredient.is_uncertain = False
            elif vs == "User Confirmed":
                ingredient.is_rejected = False
                ingredient.is_confirmed = True
                ingredient.is_uncertain = False
            elif vs == "Needs Verification":
                ingredient.is_rejected = False
                ingredient.is_confirmed = False
                ingredient.is_uncertain = True
            else:
                ingredient.is_rejected = False
                ingredient.is_confirmed = False
                ingredient.is_uncertain = False

        if "is_rejected" in fields and payload.is_rejected is not None:
            ingredient.is_rejected = payload.is_rejected
            if payload.is_rejected:
                ingredient.is_confirmed = False
                ingredient.is_uncertain = False
        if "is_confirmed" in fields and payload.is_confirmed is not None:
            ingredient.is_confirmed = payload.is_confirmed
            if payload.is_confirmed:
                ingredient.is_rejected = False
                ingredient.is_uncertain = False
        if "is_uncertain" in fields and payload.is_uncertain is not None:
            ingredient.is_uncertain = payload.is_uncertain
            if payload.is_uncertain and not ingredient.is_rejected:
                ingredient.is_confirmed = False
        if "quantity" in fields:
            ingredient.quantity = payload.quantity
        if "unit" in fields:
            ingredient.unit = payload.unit

        saved = self.scans.save_ingredient(ingredient)
        next_bbox = (saved.x_min, saved.y_min, saved.x_max, saved.y_max)
        feedback_action: str | None = None
        if not prev_rejected and saved.is_rejected:
            feedback_action = "rejected"
        elif saved.name != prev_name:
            feedback_action = "label_corrected"
        elif next_bbox != prev_bbox:
            feedback_action = "bbox_adjusted"
        elif not prev_confirmed and saved.is_confirmed:
            feedback_action = "confirmed"

        if feedback_action is not None:
            self.feedback.record_correction(
                settings=self.settings,
                scan=scan,
                feedback_action=feedback_action,
                original_label=prev_raw if feedback_action in ("label_corrected", "rejected") else prev_name,
                corrected_label=None if feedback_action == "rejected" else saved.name,
                confidence=saved.confidence,
                detection_source=previous_source,
                detection_model=saved.detection_model,
                bbox=next_bbox,
                verification_status=saved.verification_status,
            )
        return DetectedIngredientResponse.model_validate(saved)

    async def rescan_image(self, *, user: User, scan_id: int) -> ScanDetailResponse:
        """Re-run local OpenCV + YOLO detection on a stored scan while keeping confirmed items."""
        api_start = time.perf_counter()
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)
        image_path = self.processor.resolve_user_image_path(
            user_id=scan.user_id,
            stored_filename=scan.image_filename,
        )
        if not image_path.is_file():
            raise NotFoundError("Stored scan image file is missing.")

        image_bgr = await run_in_threadpool(
            lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
            image_path,
        )
        if image_bgr is None:
            raise DomainValidationError("Stored scan image could not be decoded.")

        orig_h, orig_w = image_bgr.shape[:2]
        infer_max = max(orig_w, orig_h)
        if infer_max > INFERENCE_MAX_DIMENSION:
            infer_scale = INFERENCE_MAX_DIMENSION / float(infer_max)
            infer_bgr = cv2.resize(
                image_bgr,
                (max(1, round(orig_w * infer_scale)), max(1, round(orig_h * infer_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            infer_bgr = image_bgr
        scale_x = orig_w / float(infer_bgr.shape[1])
        scale_y = orig_h / float(infer_bgr.shape[0])

        async with self.ai_registry.vision_semaphore:
            det_res = await run_in_threadpool(
                self.ai_registry.detector.detect,
                infer_bgr,
                scale_x=scale_x,
                scale_y=scale_y,
            )

        # Preserve user-confirmed, user-rejected, and manually added rows; replace pending auto rows.
        kept_boxes: list[tuple[str, list[float] | None]] = []
        confirmed_known: list[DetectedObject] = []
        for item in list(scan.ingredients):
            should_keep = item.is_confirmed or item.is_rejected or item.source == "manual"
            if should_keep:
                item_box = (
                    [item.x_min, item.y_min, item.x_max, item.y_max]
                    if None not in (item.x_min, item.y_min, item.x_max, item.y_max)
                    else None
                )
                kept_boxes.append((item.name, item_box))
                if item.is_confirmed and not item.is_rejected and item_box is not None:
                    confirmed_known.append(
                        DetectedObject(
                            name=item.name,
                            raw_label=item.raw_label or item.name,
                            confidence=item.confidence,
                            bbox=item_box,
                            mapping_status="supported",
                            is_uncertain=False,
                        )
                    )
            else:
                self.session.delete(item)
        self.session.flush()

        fresh_dets: list[DetectedObject] = []
        for det in det_res.detections:
            if any(
                kbox is not None
                and compute_box_overlap(det.bbox, kbox)[0] >= self.settings.YOLO_NMS_IOU
                for _, kbox in kept_boxes
            ):
                continue
            fresh_dets.append(det)

        gemini_analysis = GeminiScanAnalysis(available=False)
        if self.settings.GEMINI_AUTO_ANALYZE_ON_SCAN and self.ai_registry.gemini.is_configured:
            async with self.ai_registry.gemini_semaphore:
                gemini_analysis = await self.ai_registry.gemini.analyze_scan_image(
                    image_bgr=infer_bgr,
                    orig_width=scan.image_width,
                    orig_height=scan.image_height,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    known_detections=confirmed_known,
                    uncertain_boxes=[(idx, det) for idx, det in enumerate(fresh_dets)],
                )

        new_rows, _ = self._build_rows_from_detections(
            yolo_dets=fresh_dets,
            detection_model_fallback=det_res.model_name,
            gemini_analysis=gemini_analysis,
            width=scan.image_width,
            height=scan.image_height,
            existing_boxes=kept_boxes,
        )
        for row in new_rows:
            row.scan_id = scan.id
            self.session.add(row)

        scan.detection_ms = det_res.detection_ms
        refreshed = self.scans.save_scan(scan)
        total_ms = round((time.perf_counter() - api_start) * 1000.0, 2)
        vision_provider = "yolov8+gemini" if gemini_analysis.available else "yolov8"
        return self._build_scan_response(
            refreshed,
            total_ms=total_ms,
            gemini_ms=gemini_analysis.analysis_ms if gemini_analysis.available else None,
            model_name=det_res.model_name,
            vision_provider=vision_provider,
            unsupported=[
                UnsupportedDetectionResponse(
                    raw_label=u.raw_label,
                    confidence=u.confidence,
                    reason=u.reason,
                )
                for u in det_res.unsupported_detections
            ],
        )

    async def verify_uncertain_ingredients(
        self,
        *,
        user: User,
        scan_id: int,
    ) -> VerifyUncertainResponse:
        """Inspect uncertain items and find missed ingredients via Google Gemini Vision."""
        start = time.perf_counter()
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)

        if not self.ai_registry.gemini.is_configured:
            return VerifyUncertainResponse(
                scan_id=scan.id,
                vlm_available=False,
                model_name=self.ai_registry.gemini.primary_model_name,
                checked_count=0,
                updated_count=0,
                missed_added_count=0,
                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                updated_ingredients=[],
            )

        image_path = self.processor.resolve_user_image_path(
            user_id=scan.user_id,
            stored_filename=scan.image_filename,
        )
        if not image_path.is_file():
            raise NotFoundError("Stored scan image file is missing.")

        image_bgr = await run_in_threadpool(
            lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
            image_path,
        )
        if image_bgr is None:
            raise DomainValidationError("Stored scan image could not be decoded.")

        known_dets: list[DetectedObject] = []
        reviewable_pairs: list[tuple[int, DetectedObject]] = []
        row_by_idx: dict[int, DetectedIngredient] = {}
        existing_boxes: list[tuple[str, list[float] | None]] = []

        for idx, item in enumerate(scan.ingredients):
            bbox = (
                [item.x_min, item.y_min, item.x_max, item.y_max]
                if None not in (item.x_min, item.y_min, item.x_max, item.y_max)
                else None
            )
            existing_boxes.append((item.name, bbox))
            if bbox is None:
                continue
            det = DetectedObject(
                name=item.name,
                raw_label=item.raw_label or item.name,
                confidence=item.confidence,
                bbox=bbox,
                mapping_status="uncertain" if item.is_uncertain else "supported",
                is_uncertain=bool(item.is_uncertain),
            )
            if not item.is_confirmed and not item.is_rejected:
                reviewable_pairs.append((idx, det))
                row_by_idx[idx] = item
            else:
                known_dets.append(det)

        async with self.ai_registry.gemini_semaphore:
            analysis = await self.ai_registry.gemini.analyze_scan_image(
                image_bgr=image_bgr,
                orig_width=scan.image_width,
                orig_height=scan.image_height,
                scale_x=1.0,
                scale_y=1.0,
                known_detections=known_dets,
                uncertain_boxes=reviewable_pairs,
            )

        if not analysis.available:
            return VerifyUncertainResponse(
                scan_id=scan.id,
                vlm_available=False,
                model_name=self.ai_registry.gemini.primary_model_name,
                checked_count=0,
                updated_count=0,
                missed_added_count=0,
                removed_count=0,
                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                updated_ingredients=[],
                ingredients=[
                    DetectedIngredientResponse.model_validate(item) for item in scan.ingredients
                ],
            )

        updated_rows: list[DetectedIngredientResponse] = []
        removed_count = 0
        for idx, verified in analysis.verified_uncertain.items():
            row = row_by_idx.get(idx)
            if row is None:
                continue
            if not verified.is_food:
                self.scans.delete_ingredient(row)
                removed_count += 1
                continue
            next_name = verified.ingredient_name or row.name
            relabeled = next_name.strip().lower() != (row.name or "").strip().lower()
            if verified.corrected_bbox is not None:
                sx1, sy1, sx2, sy2 = _sanitize_bbox_coords(
                    verified.corrected_bbox,
                    width=scan.image_width,
                    height=scan.image_height,
                )
                row.x_min = sx1
                row.y_min = sy1
                row.x_max = sx2
                row.y_max = sy2
            row.name = next_name
            row.raw_label = f"gemini:{verified.raw_name}"
            row.confidence = verified.confidence
            row.source = "gemini" if relabeled else (row.source or "yolo")
            row.detection_model = analysis.model_name if relabeled else f"{row.detection_model or 'yolo'}+gemini"[:80]
            row.is_uncertain = verified.needs_verification
            row.is_confirmed = False
            row.is_rejected = False
            saved = self.scans.save_ingredient(row)
            updated_rows.append(DetectedIngredientResponse.model_validate(saved))

        missed_merged = merge_missed_gemini_detections(
            existing_boxes=existing_boxes,
            missed_items=analysis.missed_ingredients,
            iou_threshold=self.settings.YOLO_NMS_IOU,
        )
        missed_added = 0
        for missed in missed_merged:
            created = self.scans.add_ingredient(
                DetectedIngredient(
                    scan_id=scan.id,
                    name=missed.name,
                    raw_label=f"gemini:{missed.raw_name}",
                    confidence=missed.confidence,
                    x_min=missed.bbox[0] if missed.bbox else None,
                    y_min=missed.bbox[1] if missed.bbox else None,
                    x_max=missed.bbox[2] if missed.bbox else None,
                    y_max=missed.bbox[3] if missed.bbox else None,
                    source="gemini",
                    detection_model=analysis.model_name,
                    is_confirmed=False,
                    is_uncertain=missed.needs_verification,
                    is_rejected=False,
                )
            )
            updated_rows.append(DetectedIngredientResponse.model_validate(created))
            missed_added += 1

        refreshed = self.scans.get_scan_with_ingredients(scan.id)
        all_ingredients = (
            [DetectedIngredientResponse.model_validate(item) for item in refreshed.ingredients]
            if refreshed is not None
            else updated_rows
        )

        return VerifyUncertainResponse(
            scan_id=scan.id,
            vlm_available=True,
            model_name=analysis.model_name,
            checked_count=len(reviewable_pairs),
            updated_count=len(updated_rows),
            missed_added_count=missed_added,
            removed_count=removed_count,
            total_ms=round((time.perf_counter() - start) * 1000.0, 2),
            updated_ingredients=updated_rows,
            ingredients=all_ingredients,
        )

    def delete_scan_ingredient(
        self,
        *,
        user: User,
        scan_id: int,
        ingredient_id: int,
    ) -> None:
        """Delete a false detection or bounding box from a user's scan."""
        scan = self._get_owned_scan_or_raise(user=user, scan_id=scan_id)
        ingredient = self.scans.get_ingredient_by_id(ingredient_id)
        if ingredient is None or ingredient.scan_id != scan.id:
            raise NotFoundError("Ingredient not found in this scan.")
        orig_name = ingredient.raw_label or ingredient.name
        orig_source = ingredient.source
        orig_model = ingredient.detection_model
        orig_conf = ingredient.confidence
        orig_bbox = (ingredient.x_min, ingredient.y_min, ingredient.x_max, ingredient.y_max)
        self.scans.delete_ingredient(ingredient)
        if orig_source != "manual":
            self.feedback.record_correction(
                settings=self.settings,
                scan=scan,
                feedback_action="deleted_false_positive",
                original_label=orig_name,
                corrected_label=None,
                confidence=orig_conf,
                detection_source=orig_source,
                detection_model=orig_model,
                bbox=orig_bbox,
                verification_status="Rejected",
            )
