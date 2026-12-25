"""Standalone local YOLO ingredient detector wrapper supporting CUDA GPU and CPU fallback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aimodel import DEFAULT_TRAINED_WEIGHTS


@dataclass(slots=True)
class TrainedDetection:
    """Single predicted ingredient detection."""

    name: str
    raw_label: str
    confidence: float
    bbox: list[float]  # [x_min, y_min, x_max, y_max]
    model_name: str


class LocalIngredientDetector:
    """Reusable local YOLO detector running offline on RTX GPU with CPU fallback."""

    def __init__(
        self,
        weights_path: Path | None = None,
        *,
        conf_threshold: float = 0.50,
        iou_threshold: float = 0.45,
    ) -> None:
        self.weights_path = weights_path or DEFAULT_TRAINED_WEIGHTS
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault(
            "YOLO_CONFIG_DIR",
            str((self.weights_path.parent / ".ultralytics").resolve()),
        )
        import torch
        from ultralytics import YOLO

        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._model = YOLO(str(self.weights_path))
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self._model.predict(dummy, conf=self.conf_threshold, device=self._device, verbose=False)

    def predict(
        self,
        image_bgr: np.ndarray,
        *,
        conf_threshold: float | None = None,
    ) -> tuple[list[TrainedDetection], float]:
        """Run inference and return detections with elapsed latency in milliseconds."""
        if self._model is None:
            self.load()
        assert self._model is not None
        thr = conf_threshold if conf_threshold is not None else self.conf_threshold
        t0 = time.perf_counter()
        res = self._model.predict(
            source=image_bgr,
            imgsz=640,
            conf=thr,
            iou=self.iou_threshold,
            agnostic_nms=True,
            device=self._device,
            verbose=False,
        )[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        items: list[TrainedDetection] = []
        names = res.names or {}
        if res.boxes is not None and len(res.boxes):
            for box, cid, conf in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                strict=True,
            ):
                lbl = str(names.get(int(cid), f"class_{int(cid)}")).strip().lower()
                items.append(
                    TrainedDetection(
                        name=lbl,
                        raw_label=lbl,
                        confidence=round(float(conf), 4),
                        bbox=[round(float(v), 2) for v in box],
                        model_name=self.weights_path.name,
                    )
                )
        return items, elapsed_ms
