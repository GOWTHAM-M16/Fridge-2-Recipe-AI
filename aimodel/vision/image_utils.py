"""Pure OpenCV image normalization and bounded crop utilities."""

from __future__ import annotations

import cv2
import numpy as np


def resize_for_inference(
    image_bgr: np.ndarray,
    *,
    max_dimension: int = 800,
) -> tuple[np.ndarray, float, float]:
    """Resize an image preserving aspect ratio and return `(resized, scale_x, scale_y)`."""
    orig_h, orig_w = image_bgr.shape[:2]
    max_dim = max(orig_w, orig_h)
    if max_dim <= max_dimension:
        return image_bgr, 1.0, 1.0
    scale = max_dimension / float(max_dim)
    target_w = max(1, round(orig_w * scale))
    target_h = max(1, round(orig_h * scale))
    resized = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized, orig_w / float(target_w), orig_h / float(target_h)


def crop_bgr_region(
    image_bgr: np.ndarray,
    *,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    min_upscale_side: int = 320,
) -> tuple[np.ndarray, float, float]:
    """Extract and optionally upscale a bounding-box crop, returning `(crop_bgr, sx, sy)`."""
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(np.floor(x_min))))
    y1 = max(0, min(h - 1, int(np.floor(y_min))))
    x2 = max(x1 + 1, min(w, int(np.ceil(x_max))))
    y2 = max(y1 + 1, min(h, int(np.ceil(y_max))))
    crop = image_bgr[y1:y2, x1:x2].copy()
    ch, cw = crop.shape[:2]
    min_side = min(cw, ch)
    if min_side < min_upscale_side:
        upscale = min(3.0, min_upscale_side / float(max(1, min_side)))
        crop = cv2.resize(
            crop,
            (round(cw * upscale), round(ch * upscale)),
            interpolation=cv2.INTER_CUBIC,
        )
    ih, iw = crop.shape[:2]
    return crop, cw / float(iw), ch / float(ih)
