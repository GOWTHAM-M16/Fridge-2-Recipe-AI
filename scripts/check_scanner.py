"""Compare local YOLO proposals with optional SigLIP crop review. No cloud inference."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ai import crop_classifier as crops
from app.ai.image_processor import ImageProcessor
from app.ai.yolo_detector import (
    DetectedObject,
    YOLOv8IngredientDetector,
    compute_box_overlap,
)
from app.core.config import Settings

RECORDED_MATCHES = 43


def require_local_weights(settings):
    paths = (
        settings.YOLO_MODEL_PATH,
        settings.ML_MODELS_DIR / "yolo" / "fruit_vegetable_yolov8m.pt",
        settings.ML_MODELS_DIR / "yolo" / "yolov8n.pt",
    )
    if not any(p.is_file() for p in paths):
        raise SystemExit("No local YOLO weights found. Run in your existing project folder.")


def improves_baseline(counts):
    return counts["after"] > max(RECORDED_MATCHES, counts["before"]) and counts["lost"] == 0


def download(directory):
    from huggingface_hub import hf_hub_download

    print("Downloading the pinned SigLIP model once (about 780 MiB).", flush=True)
    for filename in crops.FILES:
        hf_hub_download(
            repo_id=crops.MODEL_ID,
            revision=crops.REVISION,
            filename=filename,
            local_dir=directory,
            token=False,
        )


def family(name):
    """Keep the FridgeComparison scoring protocol fixed across versions."""
    name = name.strip().lower().replace("_", " ")
    aliases = {
        "capsicum": "bell pepper",
        "red onion": "onion",
        "red cabbage": "cabbage",
        "beet": "beetroot",
        "cherry tomato": "tomato",
        "brinjal": "eggplant",
        "spring onion": "green onion",
        "aubergine": "eggplant",
        "grape": "grapes",
        "cantaloupe": "melon",
        "raw chicken": "chicken",
        "romaine lettuce": "lettuce",
        "mandarin orange": "orange",
    }
    return "bell pepper" if name.endswith(" bell pepper") else aliases.get(name, name)


def matches(spots, predictions):
    found = set()
    for item in sorted(predictions, key=lambda d: -d.confidence):
        options = [
            (compute_box_overlap(item.bbox, box)[0], i)
            for i, (label, *box) in enumerate(spots)
            if i not in found and family(label) == family(item.name)
        ]
        overlap, index = max(options, default=(0, -1))
        if overlap >= 0.5:
            found.add(index)
    return found


def replay_items(rows, width, height):
    items = []
    for row in rows:
        x, y, u, v = row["bbox"]
        if not (0 <= x < u <= width and 0 <= y < v <= height):
            raise ValueError("Recorded box does not fit this photo")
        label = row["label"]
        status = "uncertain" if "(verify" in label or "unknown" in label.lower() else "supported"
        items.append(
            DetectedObject(
                label,
                row["raw"],
                row["score"],
                row["bbox"],
                status,
                row["review"],
                row["model"],
            )
        )
    return items


def compare(settings, directory, report=None):
    import torch

    ref = json.loads((ROOT / "tests" / "fixtures" / "fridge_regions.json").read_bytes())
    replay = json.loads(report.read_bytes())["original"]["photos"] if report else None
    detector = YOLOv8IngredientDetector(settings)
    if replay is None:
        detector.load_model()
    reviewer = crops.CropClassifier(directory, detector.class_mapping.supported_classes)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(
        f"Device {device}. Using {'saved' if report else 'live'} YOLO proposals.",
        flush=True,
    )
    counts = Counter()
    gained, lost = Counter(), Counter()
    with tempfile.TemporaryDirectory() as tmp:
        processor = ImageProcessor(settings.model_copy(update={"STORAGE_DIR": Path(tmp)}))
        for name, target in ref.items():
            raw = (ROOT / "tests" / "fixtures" / "fridge" / name).read_bytes()
            image = processor.validate_and_preprocess_upload(raw_bytes=raw, user_id=1)
            if (image.width, image.height) != (target["width"], target["height"]):
                raise ValueError(f"Unexpected dimensions for {name}")
            scale = {"scale_x": image.scale_to_original_x, "scale_y": image.scale_to_original_y}
            if replay is None:
                before = detector.detect(image.inference_bgr, **scale).detections
            else:
                before = replay_items(replay[name]["predictions"], image.width, image.height)
            start = perf_counter()
            after = reviewer.refine(
                image.inference_bgr, before, **scale, device=device, strict=True
            )
            ms = (perf_counter() - start) * 1000
            spots = target["spots"]
            old, new = matches(spots, before), matches(spots, after)
            gained.update(spots[i][0] for i in new - old)
            lost.update(spots[i][0] for i in old - new)
            counts.update(
                before=len(old),
                after=len(new),
                total=len(spots),
                boxes=len(before),
                changed=sum(x.name != y.name for x, y in zip(before, after, strict=True)),
            )
            print(
                f"{len(old):2d} -> {len(new):2d} / {len(spots):2d}  crop review {ms:.0f} ms  {name}",
                flush=True,
            )
    print(
        f"Selected regions at IoU >= 0.50: {counts['before']} -> {counts['after']} / {counts['total']}"
    )
    print("Gained", dict(gained), "Lost", dict(lost))
    counts["lost"] = sum(lost.values())
    print(
        f"Changed {counts['changed']} labels across {counts['boxes']} boxes. "
        "Partial labels cannot measure precision or overall accuracy."
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--setup",
        action="store_true",
        help="Download, test on local weights and activate only on improvement",
    )
    mode.add_argument(
        "--report",
        type=Path,
        help="Replay a FridgeComparison JSON with the installed classifier",
    )
    mode.add_argument(
        "--disable",
        action="store_true",
        help="Return to the previous verifier on next restart",
    )
    args = parser.parse_args()
    settings = Settings()
    directory = crops.model_directory(settings.ML_MODELS_DIR)
    marker = directory / "enabled"
    if args.disable:
        marker.unlink(missing_ok=True)
        print("Crop classifier disabled. Restart the backend.")
        return
    if args.report is None:
        require_local_weights(settings)
    if args.setup:
        download(directory)
    if not all((directory / name).is_file() for name in crops.FILES):
        raise SystemExit("Missing local SigLIP files. Run with --setup first.")
    counts = compare(settings, directory, args.report)
    if args.setup:
        if improves_baseline(counts):
            marker.write_text(crops.REVISION + "\n", encoding="ascii")
            print("Enabled for the next backend start. Use --disable to switch back.")
        else:
            print(
                "Must beat the recorded and local baselines with no lost matches. Activation unchanged."
            )


if __name__ == "__main__":
    main()
