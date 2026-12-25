"""OpenCV & Pillow image validation, preprocessing, secure storage, and region cropping."""

import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import Settings
from app.core.exceptions import DomainValidationError

SUPPORTED_FORMATS: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


def _has_supported_magic_bytes(raw_bytes: bytes) -> bool:
    """Fast header check for JPEG, PNG, or WebP magic bytes before decoding."""
    if len(raw_bytes) < 12:
        return False
    is_jpeg = raw_bytes.startswith(b"\xff\xd8\xff")
    is_png = raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
    return is_jpeg or is_png or is_webp

MIN_IMAGE_DIMENSION = 32
MIN_CROP_DIMENSION = 16
MAX_STORED_DIMENSION = 1920
INFERENCE_MAX_DIMENSION = 1280


@dataclass(slots=True)
class PreprocessedImageResult:
    """Metadata and arrays produced after validating and normalizing an upload."""

    stored_filename: str
    stored_path: Path
    image_format: str
    width: int
    height: int
    inference_bgr: np.ndarray
    normalized_rgb_float: np.ndarray
    scale_to_original_x: float
    scale_to_original_y: float
    preprocessing_ms: float


@dataclass(slots=True)
class PreprocessedCropResult:
    """Validated OpenCV crop ready for fine-grained detection."""

    crop_bgr: np.ndarray
    crop_width: int
    crop_height: int
    scale_to_crop_x: float
    scale_to_crop_y: float
    clamped_bbox: tuple[float, float, float, float]
    preprocessing_ms: float


class ImageProcessor:
    """Handles upload validation, OpenCV preprocessing, secure disk storage, and cropping."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.uploads_dir = (settings.STORAGE_DIR / "uploads").resolve()
        self.crops_dir = (settings.STORAGE_DIR / "crops").resolve()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

    def resolve_user_image_path(self, *, user_id: int, stored_filename: str) -> Path:
        """Safely resolve a stored scan image path and prevent directory traversal."""
        safe_name = Path(stored_filename).name
        if safe_name != stored_filename:
            raise DomainValidationError("Invalid image filename.")

        user_dir = (self.uploads_dir / f"user_{user_id}").resolve()
        candidate = (user_dir / safe_name).resolve()
        if user_dir not in candidate.parents:
            raise DomainValidationError("Invalid image storage path.")
        return candidate

    def validate_and_preprocess_upload(
        self,
        *,
        raw_bytes: bytes,
        user_id: int,
    ) -> PreprocessedImageResult:
        """Validate upload size/format/dimensions, normalize via OpenCV, and persist safely."""
        start = time.perf_counter()

        if not raw_bytes:
            raise DomainValidationError("Uploaded image file is empty.")
        if len(raw_bytes) > self.settings.max_upload_size_bytes:
            raise DomainValidationError(
                f"Image exceeds maximum allowed size of {self.settings.MAX_UPLOAD_SIZE_MB} MB."
            )
        if not _has_supported_magic_bytes(raw_bytes):
            raise DomainValidationError(
                "Unsupported image format. Only JPEG, PNG, and WebP are accepted."
            )

        try:
            with Image.open(BytesIO(raw_bytes), formats=["JPEG", "PNG", "WEBP"]) as img:
                img.verify()
            with Image.open(BytesIO(raw_bytes), formats=["JPEG", "PNG", "WEBP"]) as img:
                detected_format = (img.format or "").upper()
                if detected_format not in SUPPORTED_FORMATS:
                    raise DomainValidationError(
                        "Unsupported image format. Only JPEG, PNG, and WebP are accepted."
                    )

                width, height = img.size
                if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                    raise DomainValidationError(
                        f"Image dimensions must be at least {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
                    )
                if (
                    width > self.settings.MAX_IMAGE_DIMENSION
                    or height > self.settings.MAX_IMAGE_DIMENSION
                ):
                    raise DomainValidationError(
                        f"Image dimensions cannot exceed {self.settings.MAX_IMAGE_DIMENSION}px."
                    )

                # Correct EXIF phone camera orientation and convert to clean RGB.
                normalized_pil = ImageOps.exif_transpose(img)
                if normalized_pil.mode in ("RGBA", "LA", "P"):
                    rgba = normalized_pil.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb_pil = Image.alpha_composite(background, rgba).convert("RGB")
                elif normalized_pil.mode != "RGB":
                    rgb_pil = normalized_pil.convert("RGB")
                else:
                    rgb_pil = normalized_pil
                rgb_array = np.array(rgb_pil, dtype=np.uint8)
        except DomainValidationError:
            raise
        except (UnidentifiedImageError, ModuleNotFoundError, OSError, ValueError) as exc:
            raise DomainValidationError("File is corrupted or not a valid image.") from exc

        bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = bgr_image.shape[:2]

        # Bound stored image to MAX_STORED_DIMENSION while preserving aspect ratio.
        max_dim = max(orig_w, orig_h)
        if max_dim > MAX_STORED_DIMENSION:
            scale = MAX_STORED_DIMENSION / float(max_dim)
            new_w = max(1, round(orig_w * scale))
            new_h = max(1, round(orig_h * scale))
            bgr_image = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        stored_h, stored_w = bgr_image.shape[:2]

        # Resize for fast inference and normalize float array.
        infer_max = max(stored_w, stored_h)
        if infer_max > INFERENCE_MAX_DIMENSION:
            infer_scale = INFERENCE_MAX_DIMENSION / float(infer_max)
            infer_w = max(1, round(stored_w * infer_scale))
            infer_h = max(1, round(stored_h * infer_scale))
            inference_bgr = cv2.resize(
                bgr_image, (infer_w, infer_h), interpolation=cv2.INTER_AREA
            )
        else:
            inference_bgr = bgr_image

        infer_h, infer_w = inference_bgr.shape[:2]
        normalized_rgb_float = (
            cv2.cvtColor(inference_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        )

        # Save securely with randomized filename under user-scoped directory.
        ext = SUPPORTED_FORMATS[detected_format]
        stored_filename = f"{uuid4().hex}{ext}"
        user_dir = (self.uploads_dir / f"user_{user_id}").resolve()
        user_dir.mkdir(parents=True, exist_ok=True)
        stored_path = (user_dir / stored_filename).resolve()

        encode_params: list[int] = []
        if detected_format == "JPEG":
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 92]
        elif detected_format == "WEBP":
            encode_params = [cv2.IMWRITE_WEBP_QUALITY, 90]

        ok, encoded_buf = cv2.imencode(ext, bgr_image, encode_params)
        if not ok:
            raise DomainValidationError("Failed to encode preprocessed image.")
        stored_path.write_bytes(encoded_buf.tobytes())

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return PreprocessedImageResult(
            stored_filename=stored_filename,
            stored_path=stored_path,
            image_format=detected_format,
            width=stored_w,
            height=stored_h,
            inference_bgr=inference_bgr,
            normalized_rgb_float=normalized_rgb_float,
            scale_to_original_x=stored_w / float(infer_w),
            scale_to_original_y=stored_h / float(infer_h),
            preprocessing_ms=elapsed_ms,
        )

    def crop_image_region(
        self,
        *,
        image_path: Path,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
    ) -> PreprocessedCropResult:
        """Crop an original-coordinate region safely via OpenCV and upscale small crops."""
        start = time.perf_counter()

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise DomainValidationError("Stored scan image could not be read.")

        img_h, img_w = image_bgr.shape[:2]
        if x_min < 0 or y_min < 0 or x_max > img_w or y_max > img_h:
            raise DomainValidationError(
                f"Bounding box [{x_min:.1f}, {y_min:.1f}, {x_max:.1f}, {y_max:.1f}] "
                f"exceeds image bounds ({img_w}x{img_h})."
            )

        x1 = int(np.floor(x_min))
        y1 = int(np.floor(y_min))
        x2 = int(np.ceil(x_max))
        y2 = int(np.ceil(y_max))
        crop_w = x2 - x1
        crop_h = y2 - y1

        if crop_w < MIN_CROP_DIMENSION or crop_h < MIN_CROP_DIMENSION:
            raise DomainValidationError(
                f"Selected crop region must be at least {MIN_CROP_DIMENSION}x{MIN_CROP_DIMENSION}px."
            )

        crop_bgr = image_bgr[y1:y2, x1:x2].copy()

        # Upscale small crops so YOLOv8 can inspect small fridge items reliably.
        min_side = min(crop_w, crop_h)
        if min_side < 320:
            upscale = min(3.0, 320.0 / float(min_side))
            target_w = round(crop_w * upscale)
            target_h = round(crop_h * upscale)
            crop_bgr = cv2.resize(crop_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        infer_h, infer_w = crop_bgr.shape[:2]
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return PreprocessedCropResult(
            crop_bgr=crop_bgr,
            crop_width=crop_w,
            crop_height=crop_h,
            scale_to_crop_x=crop_w / float(infer_w),
            scale_to_crop_y=crop_h / float(infer_h),
            clamped_bbox=(float(x1), float(y1), float(x2), float(y2)),
            preprocessing_ms=elapsed_ms,
        )
