"""Optional offline SigLIP second opinion on existing YOLO boxes."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from threading import Lock

import cv2
from PIL import Image

from app.ai.yolo_detector import DetectedObject, canonical_ingredient_family, review_floor

MODEL_ID = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
FILES = ("model.safetensors", "config.json", "tokenizer.json", "preprocessor_config.json")
BATCH_SIZE = 8
# Heuristic logit margins, not probability thresholds. Check them on new images
# before promoting this experimental review step beyond a local trial.
MIN_LOGIT = -1.0
MIN_LEAD = 3.0
HIGH_CONFIDENCE_LEAD = 3.5
logger = logging.getLogger(__name__)


def model_directory(models_dir: Path) -> Path:
    return models_dir / "vlm" / MODEL_ID.split("/")[-1]


def active(path: Path) -> bool:
    try:
        return (path / "enabled").read_text(encoding="ascii").strip() == REVISION and all(
            (path / f).is_file() for f in FILES
        )
    except (OSError, UnicodeError):
        return False


def crop_region(image, bbox, sx, sy):
    """Detector boxes use the original photo's units. Pixels here may be downscaled."""
    x, y, u, v = (c / scale for c, scale in zip(bbox, (sx, sy, sx, sy), strict=True))
    if u <= x or v <= y:
        return None
    px, py = max(3, 0.06 * (u - x)), max(3, 0.06 * (v - y))
    crop = image[
        max(0, int(y - py)) : max(0, int(v + py)), max(0, int(x - px)) : max(0, int(u + px))
    ]
    if min(crop.shape[:2]) < 12:
        return None
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def choose_label(
    det: DetectedObject, names: list[str], logits: list[float], *, uncertain_below_confidence=0.65
) -> DetectedObject:
    """Keep ambiguous results and same-family variants intact. Only suggest changes."""
    if len(names) < 2 or len(names) != len(logits) or not all(map(math.isfinite, logits)):
        return det
    leader = max(range(len(names)), key=logits.__getitem__)
    label = names[leader]
    group = canonical_ingredient_family(label)
    runner = max(
        (v for n, v in zip(names, logits, strict=True) if canonical_ingredient_family(n) != group),
        default=math.inf,
    )
    score = logits[leader]
    if score < MIN_LOGIT:
        return det
    if group == canonical_ingredient_family(det.name):
        # A generic "pepper" vote cannot resolve the color, or overrule
        # conflicting local detectors. Never promote a low-scoring crop.
        if (
            det.is_uncertain
            and det.mapping_status == "supported"
            and label.casefold() == det.name.casefold()
            and "conflict:" not in det.raw_label
            and review_floor(uncertain_below_confidence)
            <= det.confidence
            < uncertain_below_confidence
            and score - max(logits[:leader] + logits[leader + 1 :]) >= HIGH_CONFIDENCE_LEAD
        ):
            return replace(det, is_uncertain=False)
        return det
    required = HIGH_CONFIDENCE_LEAD if det.confidence >= 0.75 else MIN_LEAD
    if score - runner < required:
        # If the original label is far behind two plausible alternatives,
        # ask for review, without guessing between those alternatives.
        current = max(
            (
                v
                for n, v in zip(names, logits, strict=True)
                if canonical_ingredient_family(n) == canonical_ingredient_family(det.name)
            ),
            default=math.inf,
        )
        if score - current >= required:
            return replace(
                det, is_uncertain=True, raw_label=f"{det.name} (conflict: {label})"[:120]
            )
        return det
    # A crop match is a new, unconfirmed prediction. Its similarity score is
    # not the probability assigned by the detector to the original class.
    return replace(
        det,
        name=label,
        raw_label=f"{label} (crop review, was {det.name})"[:120],
        confidence=round(1.0 / (1.0 + math.exp(-score)), 4),
        is_uncertain=True,
        model_name=MODEL_ID,
    )


class CropClassifier:
    """Load once, cache the food text vectors and score small batches on the detector device."""

    def __init__(self, directory: Path, supported_classes: dict):
        self.directory = directory
        self.names = sorted({x["ingredient_name"] for x in supported_classes.values()})
        self._lock = Lock()
        self._runtime = None
        self._failed = False

    def unload(self):
        with self._lock:
            self._runtime = None
            self._failed = False

    def _load(self, device):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoImageProcessor, AutoModel

        tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        tokenizer.enable_padding(length=64, pad_id=tokenizer.token_to_id("</s>"), pad_token="</s>")
        processor = AutoImageProcessor.from_pretrained(self.directory, local_files_only=True)
        model = (
            AutoModel.from_pretrained(
                self.directory,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            )
            .eval()
            .to(device)
        )
        prompts = ["a photo of a " + ("bell pepper" if n == "capsicum" else n) for n in self.names]
        encoded = tokenizer.encode_batch(prompts)
        vectors = []
        for i in range(0, len(encoded), 32):
            ids = torch.tensor([row.ids for row in encoded[i : i + 32]], device=device)
            features = model.get_text_features(input_ids=ids)
            vectors.append(_unit_vectors(features))
        return device, processor, model, torch.cat(vectors).T.contiguous()

    def _classify(self, crops, device):
        import torch

        with torch.inference_mode():
            if self._runtime is None or self._runtime[0] != device:
                self._runtime = self._load(device)
            _, processor, model, vectors = self._runtime
            inputs = processor(images=crops, return_tensors="pt").to(device, dtype=model.dtype)
            features = _unit_vectors(model.get_image_features(**inputs))
            logits = (
                features @ vectors
            ) * model.logit_scale.float().exp() + model.logit_bias.float()
            return logits.cpu().tolist()

    def refine(
        self,
        image,
        detections,
        *,
        scale_x=1.0,
        scale_y=1.0,
        device="cpu",
        strict=False,
        uncertain_below_confidence=0.65,
    ):
        """Preserve the entire original scan if the optional verifier fails."""
        with self._lock:
            if self._failed and not strict:
                return detections
            try:
                result = list(detections)
                eligible = [
                    i for i, item in enumerate(detections) if item.mapping_status == "supported"
                ]
                for start in range(0, len(eligible), BATCH_SIZE):
                    batch = []
                    for i in eligible[start : start + BATCH_SIZE]:
                        crop = crop_region(image, detections[i].bbox, scale_x, scale_y)
                        if crop is not None:
                            batch.append((i, crop))
                    if not batch:
                        continue
                    rows = self._classify([c for _, c in batch], device)
                    for (idx, _), logits in zip(batch, rows, strict=True):
                        result[idx] = choose_label(
                            detections[idx],
                            self.names,
                            logits,
                            uncertain_below_confidence=uncertain_below_confidence,
                        )
                return result
            except Exception:
                # Native tokenizer and image processing errors can surface as
                # plain exceptions. A failed optional model must not break uploads.
                if strict:
                    raise
                self._runtime = None
                self._failed = True
                logger.exception("Crop model unavailable. Keeping YOLO results until restart.")
                return detections


def _unit_vectors(output):
    from torch.nn.functional import normalize

    return normalize(getattr(output, "pooler_output", output).float(), dim=-1)
