"""Phase 6 unit tests: OpenCV region cropping bounds and upscaling."""

from pathlib import Path

import pytest
from PIL import Image

from app.ai.image_processor import MIN_CROP_DIMENSION, ImageProcessor
from app.core.config import Settings
from app.core.exceptions import DomainValidationError


def test_opencv_crop_region_validates_bounds_and_upscales_small_crops(tmp_path: Path) -> None:
    """Verify ImageProcessor crops valid bounds, upscales small crops, and rejects invalid boxes."""
    settings = Settings(STORAGE_DIR=tmp_path / "storage")
    processor = ImageProcessor(settings)

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (640, 480), color=(180, 90, 40)).save(img_path, format="JPEG")

    # Small valid crop (80x60) gets upscaled for reliable crop recognition
    crop = processor.crop_image_region(
        image_path=img_path,
        x_min=100.0,
        y_min=120.0,
        x_max=180.0,
        y_max=180.0,
    )
    assert crop.crop_width == 80
    assert crop.crop_height == 60
    assert crop.clamped_bbox == (100.0, 120.0, 180.0, 180.0)
    assert crop.crop_bgr.shape[0] >= 60
    assert crop.crop_bgr.shape[1] >= 80
    assert crop.preprocessing_ms >= 0.0

    # Out-of-image bounds rejected
    with pytest.raises(DomainValidationError):
        processor.crop_image_region(
            image_path=img_path,
            x_min=500.0,
            y_min=100.0,
            x_max=700.0,
            y_max=200.0,
        )

    # Tiny crop smaller than MIN_CROP_DIMENSION rejected
    with pytest.raises(DomainValidationError):
        processor.crop_image_region(
            image_path=img_path,
            x_min=10.0,
            y_min=10.0,
            x_max=10.0 + MIN_CROP_DIMENSION - 4,
            y_max=10.0 + MIN_CROP_DIMENSION - 4,
        )
