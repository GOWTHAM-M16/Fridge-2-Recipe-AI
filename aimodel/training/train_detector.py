"""Stage 4/5 reproducible transfer-learning trainer optimized for RTX 3050 (6 GB VRAM) and 16 GB RAM."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str((PROJECT_ROOT / "ml_models" / "yolo" / ".ultralytics").resolve()),
)
os.environ.setdefault(
    "MPLCONFIGDIR",
    str((PROJECT_ROOT / "ml_models" / "yolo" / ".matplotlib").resolve()),
)

from ultralytics import YOLO

DATA_YAML = PROJECT_ROOT / "aimodel" / "datasets" / "processed" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "aimodel" / "training" / "runs"
WEIGHTS_OUT_DIR = PROJECT_ROOT / "aimodel" / "weights"

MODEL_PRESETS: dict[str, dict[str, str | Path]] = {
    "yolo11n": {
        "weights": PROJECT_ROOT / "ml_models" / "smart-fridge-yolo11n" / "best.pt",
        "architecture": "YOLO11n (Smart-Fridge pretrained backbone + C3k2/C2PSA)",
        "run_name": "fridge2recipe_yolo11n",
        "best_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolo11n_best.pt",
        "last_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolo11n_last.pt",
    },
    "yolov8m": {
        "weights": PROJECT_ROOT / "ml_models" / "yolo" / "fruit_vegetable_yolov8m.pt",
        "architecture": "YOLOv8m (Fruit/Veg produce backbone)",
        "run_name": "fridge2recipe_yolov8m",
        "best_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolov8m_best.pt",
        "last_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolov8m_last.pt",
    },
    "yolo26n": {
        "weights": PROJECT_ROOT / "ml_models" / "candidates" / "yolo26n.pt",
        "architecture": "YOLO26n (NMS-free end2end)",
        "run_name": "fridge2recipe_yolo26n",
        "best_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolo26n_best.pt",
        "last_out": WEIGHTS_OUT_DIR / "fridge2recipe_yolo26n_last.pt",
    },
}


def set_reproducible(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    *,
    preset_key: str = "yolo11n",
    epochs: int = 80,
    patience: int = 15,
    initial_batch: int = 8,
    imgsz: int = 640,
    seed: int = 42,
) -> Path:
    if preset_key not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset '{preset_key}'. Choose from {list(MODEL_PRESETS)}.")

    preset = MODEL_PRESETS[preset_key]
    pretrained_weights = Path(preset["weights"])
    final_best_path = Path(preset["best_out"])
    final_last_path = Path(preset["last_out"])
    run_name = str(preset["run_name"])
    training_report_path = RUNS_DIR / run_name / "training_summary.json"

    set_reproducible(seed)
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Processed dataset data.yaml not found at {DATA_YAML}")
    if not pretrained_weights.is_file():
        raise FileNotFoundError(f"Pretrained weights missing at {pretrained_weights}")

    WEIGHTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    cuda_ok = torch.cuda.is_available()
    device: int | str = 0 if cuda_ok else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )
    print(f"PyTorch={torch.__version__} CUDA={cuda_ok} Device={gpu_name} VRAM={vram_total_gb} GB")

    attempts = [
        {"batch": initial_batch, "workers": 2, "imgsz": imgsz},
        {"batch": 4, "workers": 2, "imgsz": imgsz},
        {"batch": 4, "workers": 0, "imgsz": imgsz},
        {"batch": 2, "workers": 0, "imgsz": min(imgsz, 512)},
    ]

    trained_dir: Path | None = None
    used_cfg: dict = {}
    t_start = time.perf_counter()

    for attempt_cfg in attempts:
        if cuda_ok:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        target_run_dir = RUNS_DIR / run_name
        if target_run_dir.exists():
            shutil.rmtree(target_run_dir)

        model = YOLO(str(pretrained_weights))
        try:
            print(
                f"Starting training ({preset_key}): imgsz={attempt_cfg['imgsz']} "
                f"epochs={epochs} patience={patience} batch={attempt_cfg['batch']} "
                f"workers={attempt_cfg['workers']} device={device} amp={cuda_ok}"
            )
            results = model.train(
                data=str(DATA_YAML),
                imgsz=attempt_cfg["imgsz"],
                batch=attempt_cfg["batch"],
                epochs=epochs,
                patience=patience,
                device=device,
                workers=attempt_cfg["workers"],
                amp=cuda_ok,
                cos_lr=True,
                cache=False,
                close_mosaic=10,
                seed=seed,
                deterministic=True,
                project=str(RUNS_DIR),
                name=run_name,
                exist_ok=True,
                verbose=True,
            )
            trained_dir = Path(results.save_dir) if hasattr(results, "save_dir") else target_run_dir
            used_cfg = attempt_cfg
            break
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg or "paging file" in msg or "shared memory" in msg:
                print(f"Memory pressure encountered ({exc}); retrying with smaller batch/imgsz...")
                continue
            raise

    if trained_dir is None:
        raise RuntimeError("Training failed across all batch/worker fallback attempts.")

    elapsed_s = round(time.perf_counter() - t_start, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if cuda_ok else 0.0
    )

    best_ckpt = trained_dir / "weights" / "best.pt"
    last_ckpt = trained_dir / "weights" / "last.pt"
    if not best_ckpt.is_file():
        best_ckpt = last_ckpt
    shutil.copy2(best_ckpt, final_best_path)
    if last_ckpt.is_file():
        shutil.copy2(last_ckpt, final_last_path)

    summary = {
        "preset": preset_key,
        "base_model": pretrained_weights.name,
        "architecture": str(preset["architecture"]),
        "final_weights": str(final_best_path),
        "last_weights": str(final_last_path) if final_last_path.is_file() else None,
        "weights_size_mb": round(final_best_path.stat().st_size / (1024**2), 2),
        "device": gpu_name,
        "pytorch_version": torch.__version__,
        "config": {
            "imgsz": used_cfg["imgsz"],
            "epochs_max": epochs,
            "patience": patience,
            "batch": used_cfg["batch"],
            "workers": used_cfg["workers"],
            "amp": cuda_ok,
            "cos_lr": True,
            "seed": seed,
        },
        "training_time_seconds": elapsed_s,
        "peak_gpu_vram_mb": peak_vram_mb,
        "run_dir": str(trained_dir),
    }
    training_report_path.parent.mkdir(parents=True, exist_ok=True)
    training_report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return final_best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune local Fridge2Recipe-AI YOLO detector.")
    parser.add_argument("--arch", choices=list(MODEL_PRESETS), default="yolo11n")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_model(
        preset_key=args.arch,
        epochs=args.epochs,
        patience=args.patience,
        initial_batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
