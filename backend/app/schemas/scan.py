"""Pydantic schemas for refrigerator scans, YOLOv8 detections, and bounding boxes."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in original image coordinates `[x_min, y_min, x_max, y_max]`."""

    x_min: float = Field(ge=0.0)
    y_min: float = Field(ge=0.0)
    x_max: float = Field(gt=0.0)
    y_max: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_geometry(self) -> "BoundingBox":
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("Bounding box requires x_max > x_min and y_max > y_min.")
        return self

    def as_list(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


class DetectedIngredientResponse(BaseModel):
    """Serialized ingredient detection tied to a fridge scan."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    scan_id: int
    name: str
    raw_label: str | None = None
    confidence: float
    bbox: list[float] | None = None
    source: str
    detection_model: str | None = None
    is_confirmed: bool
    is_uncertain: bool
    is_rejected: bool = False
    verification_status: Literal[
        "Detected", "Needs Verification", "User Confirmed", "Rejected"
    ] = "Detected"
    quantity: float | None = None
    unit: str | None = None
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def label_confidence(self) -> float | None:
        """The stored detector score need not belong to the displayed label."""
        if self.source == "manual" or self.detection_model == "SmolVLM":
            return None
        if self.source == "gemini" or (self.detection_model or "").endswith("+gemini"):
            return self.confidence
        # Also support scans saved before the verifier was named in the model field.
        raw = (self.raw_label or "").casefold()
        if self.name.casefold().startswith("unknown") or any(
            tag in raw for tag in ("(verified from ", "(verified crop)", "(crop review,", "(identified crop)")
        ):
            return None
        return self.confidence

    @model_validator(mode="before")
    @classmethod
    def extract_bbox_from_orm(cls, value: object) -> object:
        """Convert ORM scalar coordinate columns into `[x_min, y_min, x_max, y_max]`."""
        if hasattr(value, "x_min"):
            x_min = value.x_min
            y_min = value.y_min
            x_max = value.x_max
            y_max = value.y_max
            bbox = (
                [x_min, y_min, x_max, y_max]
                if None not in (x_min, y_min, x_max, y_max)
                else None
            )
            is_rejected = bool(getattr(value, "is_rejected", False))
            if is_rejected:
                v_status = "Rejected"
            elif value.is_confirmed:
                v_status = "User Confirmed"
            elif value.is_uncertain:
                v_status = "Needs Verification"
            else:
                v_status = "Detected"
            return {
                "id": value.id,
                "scan_id": value.scan_id,
                "name": value.name,
                "raw_label": value.raw_label,
                "confidence": value.confidence,
                "bbox": bbox,
                "source": value.source,
                "detection_model": getattr(value, "detection_model", None) or value.source,
                "is_confirmed": value.is_confirmed,
                "is_uncertain": value.is_uncertain,
                "is_rejected": is_rejected,
                "verification_status": v_status,
                "quantity": value.quantity,
                "unit": value.unit,
                "created_at": value.created_at,
                "updated_at": value.updated_at,
            }
        return value


class UnsupportedDetectionResponse(BaseModel):
    """Information about raw detections excluded by ingredient class mapping."""

    raw_label: str
    confidence: float
    reason: str


class ScanDetailResponse(BaseModel):
    """Complete scan metadata, processing timings, and detected ingredients."""

    id: int
    user_id: int
    image_filename: str
    image_url: str
    image_width: int
    image_height: int
    image_format: str
    preprocessing_ms: float | None = None
    detection_ms: float | None = None
    gemini_ms: float | None = None
    total_ms: float | None = None
    status: str
    model_name: str | None = None
    vision_provider: str = "yolov8"
    created_at: datetime
    ingredients: list[DetectedIngredientResponse]
    unsupported_detections: list[UnsupportedDetectionResponse] = Field(default_factory=list)


class CropDetectRequest(BaseModel):
    """Region coordinates in original image space for OpenCV cropping & re-detection."""

    bbox: BoundingBox
    ingredient_id: int | None = None
    conf_threshold: float | None = Field(default=None, ge=0.05, le=0.95)


class CropDetectCandidateResponse(BaseModel):
    """Detection candidate returned from analyzing a cropped bounding box."""

    name: str
    raw_label: str
    confidence: float
    bbox_in_original: list[float]
    mapping_status: str
    is_uncertain: bool


class CropDetectResponse(BaseModel):
    """Result of OpenCV crop and YOLOv8 region inspection."""

    scan_id: int
    submitted_bbox: list[float]
    crop_width: int
    crop_height: int
    preprocessing_ms: float
    detection_ms: float
    total_ms: float
    detected: bool
    top_detection: CropDetectCandidateResponse | None = None
    candidates: list[CropDetectCandidateResponse] = Field(default_factory=list)
    updated_ingredient: DetectedIngredientResponse | None = None


class IngredientCreateRequest(BaseModel):
    """Create a manually drawn/added ingredient entry inside a scan."""

    name: str = Field(min_length=1, max_length=120)
    bbox: BoundingBox | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Literal["manual", "crop", "yolo", "gemini"] = "manual"
    detection_model: str | None = None
    is_confirmed: bool = True
    is_uncertain: bool = False
    is_rejected: bool = False
    quantity: float | None = Field(default=None, gt=0.0, le=10000.0)
    unit: str | None = Field(default=None, max_length=32)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("Ingredient name cannot be blank.")
        return cleaned

    @field_validator("unit")
    @classmethod
    def normalize_unit(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class IngredientUpdateRequest(BaseModel):
    """Update ingredient label, confirmation status, bounding box, or quantity."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    bbox: BoundingBox | None = None
    is_confirmed: bool | None = None
    is_uncertain: bool | None = None
    is_rejected: bool | None = None
    verification_status: Literal[
        "Detected", "Needs Verification", "User Confirmed", "Rejected"
    ] | None = None
    quantity: float | None = Field(default=None, gt=0.0, le=10000.0)
    unit: str | None = Field(default=None, max_length=32)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("Ingredient name cannot be blank.")
        return cleaned

    @field_validator("unit")
    @classmethod
    def normalize_unit(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None



class VerifyUncertainResponse(BaseModel):
    """Result of secondary Gemini Vision verification and missed-item inspection."""

    scan_id: int
    vlm_available: bool
    model_name: str
    checked_count: int
    updated_count: int
    missed_added_count: int = 0
    removed_count: int = 0
    total_ms: float
    updated_ingredients: list[DetectedIngredientResponse] = Field(default_factory=list)
    ingredients: list[DetectedIngredientResponse] = Field(default_factory=list)
