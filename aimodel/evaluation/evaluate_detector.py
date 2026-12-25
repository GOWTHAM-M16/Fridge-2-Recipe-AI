"""Rigorous detector evaluation, val-based threshold calibration, and model comparison."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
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
PROCESSED_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "processed"
HOLDOUT_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "fridge_holdout_eval"
EVAL_OUT_PATH = PROJECT_ROOT / "aimodel" / "evaluation" / "evaluation_report.json"

TARGET_CLASSES = [
    "apple",
    "banana",
    "tomato",
    "broccoli",
    "carrot",
    "orange",
    "onion",
    "potato",
    "egg",
    "cucumber",
    "cabbage",
    "capsicum",
]
TARGET_NAME_TO_ID = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

# Normalize external pretrained names when evaluating zero-shot baselines fairly on 12 classes.
RAW_SYNONYM_TO_TARGET_ID: dict[str, int] = {
    **TARGET_NAME_TO_ID,
    "clementine": TARGET_NAME_TO_ID["orange"],
    "mandarin orange": TARGET_NAME_TO_ID["orange"],
    "orange/orange fruit": TARGET_NAME_TO_ID["orange"],
    "cucumber/cuke": TARGET_NAME_TO_ID["cucumber"],
    "bell pepper/capsicum": TARGET_NAME_TO_ID["capsicum"],
    "bell pepper": TARGET_NAME_TO_ID["capsicum"],
    "eggs": TARGET_NAME_TO_ID["egg"],
}


def compute_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _map_pred_class(raw_label: str) -> int | None:
    return RAW_SYNONYM_TO_TARGET_ID.get(raw_label.strip().lower())


def _load_gt_boxes(img_path: Path, lbl_path: Path) -> list[dict]:
    im = cv2.imread(str(img_path))
    if im is None or not lbl_path.is_file():
        return []
    h, w = im.shape[:2]
    gts: list[dict] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        if cid < 0 or cid >= len(TARGET_CLASSES):
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        gts.append(
            {
                "cls": cid,
                "bbox": [
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ],
            }
        )
    return gts


def collect_split_predictions(
    model: YOLO,
    *,
    img_dir: Path,
    lbl_dir: Path,
    device: str,
    min_conf: float = 0.20,
    iou_nms: float = 0.45,
) -> tuple[list[dict], list[float]]:
    """Run prediction once at low `min_conf` so threshold sweeps need no redundant GPU passes."""
    samples: list[dict] = []
    times_ms: list[float] = []

    for img_path in sorted(img_dir.glob("*")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        gts = _load_gt_boxes(img_path, lbl_path)

        t0 = time.perf_counter()
        res = model.predict(
            str(img_path),
            imgsz=640,
            conf=min_conf,
            iou=iou_nms,
            agnostic_nms=True,
            device=device,
            verbose=False,
        )[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        preds: list[dict] = []
        names_map = res.names or {}
        if res.boxes is not None and len(res.boxes):
            for box, cid, conf in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                strict=True,
            ):
                raw_label = str(names_map.get(int(cid), "")).strip().lower()
                mapped_cid = _map_pred_class(raw_label)
                if mapped_cid is None:
                    continue
                preds.append({"cls": mapped_cid, "conf": float(conf), "bbox": box})

        samples.append({"image": img_path.name, "gts": gts, "preds": preds})
    return samples, times_ms


def score_samples(
    samples: list[dict],
    *,
    class_thresholds: dict[str, float] | None = None,
    default_conf: float = 0.50,
    iou_match: float = 0.45,
) -> dict:
    """Compute overall + per-class P/R/F1, FP, FN, duplicate overlaps, and mean matched IoU."""
    thr_by_cid = {
        idx: float((class_thresholds or {}).get(name, default_conf))
        for idx, name in enumerate(TARGET_CLASSES)
    }
    tp = fp = fn = dup_boxes = 0
    matched_ious: list[float] = []
    cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for c in TARGET_CLASSES}
    confusions: dict[str, int] = defaultdict(int)
    per_image: list[dict] = []

    for item in samples:
        gts = item["gts"]
        preds = [
            p for p in item["preds"] if p["conf"] >= thr_by_cid.get(p["cls"], default_conf)
        ]

        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if compute_iou(preds[i]["bbox"], preds[j]["bbox"]) >= 0.45:
                    dup_boxes += 1

        matched_gt: set[int] = set()
        img_tp = img_fp = 0
        wrong_cls: list[str] = []

        for p in sorted(preds, key=lambda x: x["conf"], reverse=True):
            best_same_iou, best_same_j = 0.0, -1
            best_any_iou, best_any_cls = 0.0, -1
            for j, g in enumerate(gts):
                iou = compute_iou(p["bbox"], g["bbox"])
                if iou > best_any_iou:
                    best_any_iou, best_any_cls = iou, g["cls"]
                if j not in matched_gt and g["cls"] == p["cls"] and iou > best_same_iou:
                    best_same_iou, best_same_j = iou, j

            p_name = TARGET_CLASSES[p["cls"]]
            if best_same_iou >= iou_match and best_same_j >= 0:
                matched_gt.add(best_same_j)
                img_tp += 1
                matched_ious.append(best_same_iou)
                cls_stats[p_name]["tp"] += 1
                cls_stats[p_name]["ious"].append(best_same_iou)
            else:
                img_fp += 1
                cls_stats[p_name]["fp"] += 1
                if best_any_iou >= iou_match and best_any_cls >= 0 and best_any_cls != p["cls"]:
                    pair = f"{TARGET_CLASSES[best_any_cls]}->{p_name}"
                    wrong_cls.append(pair)
                    confusions[pair] += 1

        for j, g in enumerate(gts):
            if j not in matched_gt:
                cls_stats[TARGET_CLASSES[g["cls"]]]["fn"] += 1

        img_fn = len(gts) - len(matched_gt)
        tp += img_tp
        fp += img_fp
        fn += img_fn
        per_image.append(
            {
                "image": item["image"],
                "gt_boxes": len(gts),
                "preds": len(preds),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "misclassified": wrong_cls,
            }
        )

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    per_class = {}
    for name in TARGET_CLASSES:
        st = cls_stats[name]
        cp = st["tp"] / max(1, st["tp"] + st["fp"])
        cr = st["tp"] / max(1, st["tp"] + st["fn"])
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_class[name] = {
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "f1": round(cf1, 4),
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "mean_matched_iou": round(float(np.mean(st["ious"])), 4) if st["ious"] else 0.0,
        }

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicate_overlaps": dup_boxes,
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "median_matched_iou": round(float(np.median(matched_ious)), 4) if matched_ious else 0.0,
        "top_confusions": dict(sorted(confusions.items(), key=lambda x: x[1], reverse=True)[:10]),
        "per_class": per_class,
        "per_image": per_image,
    }


def calibrate_thresholds_on_val(val_samples: list[dict]) -> dict[str, float]:
    """Select per-class confidence threshold in `[0.35, 0.65]` on val split without sacrificing recall."""
    base_metrics = score_samples(val_samples, default_conf=0.50)["per_class"]
    candidates = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    calibrated: dict[str, float] = {}

    for name in TARGET_CLASSES:
        base_r = base_metrics[name]["recall"]
        base_f1 = base_metrics[name]["f1"]
        best_thr = 0.50
        best_f1 = base_f1

        for thr in candidates:
            metrics = score_samples(val_samples, class_thresholds={name: thr}, default_conf=0.50)["per_class"][name]
            # Guard against boosting precision by collapsing recall below baseline - 0.04
            if metrics["recall"] >= max(0.0, base_r - 0.04) and metrics["f1"] > best_f1 + 0.015:
                best_f1 = metrics["f1"]
                best_thr = thr
        calibrated[name] = round(best_thr, 2)
    return calibrated


def evaluate_single_model(weights_path: Path, *, run_cpu_bench: bool = True) -> dict:
    """Evaluate one YOLO checkpoint across val (calibration), test (160 imgs), and holdout (IMG1)."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(str(weights_path))
    model_names = [str(n).strip().lower() for n in (model.names or {}).values()]
    is_exact_target_classes = model_names == TARGET_CLASSES

    val_map = {}
    if is_exact_target_classes:
        val_res = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=640,
            batch=8,
            device=device,
            workers=0,
            plots=False,
            verbose=False,
        )
        val_map = {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "f1_score": round(
                (2 * float(val_res.box.mp) * float(val_res.box.mr))
                / max(1e-9, float(val_res.box.mp) + float(val_res.box.mr)),
                4,
            ),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "per_class_ap50": {
                TARGET_CLASSES[i]: round(float(ap), 4)
                for i, ap in zip(val_res.box.ap_class_index.tolist(), val_res.box.ap50.tolist(), strict=True)
            },
        }

    # Warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=640, conf=0.50, device=device, verbose=False)

    val_samples, _ = collect_split_predictions(
        model,
        img_dir=PROCESSED_DIR / "images" / "val",
        lbl_dir=PROCESSED_DIR / "labels" / "val",
        device=device,
        min_conf=0.25,
    )
    calibrated_thresholds = calibrate_thresholds_on_val(val_samples)

    test_samples, test_times = collect_split_predictions(
        model,
        img_dir=PROCESSED_DIR / "images" / "test",
        lbl_dir=PROCESSED_DIR / "labels" / "test",
        device=device,
        min_conf=0.25,
    )
    test_uniform = score_samples(test_samples, default_conf=0.50)
    test_calibrated = score_samples(test_samples, class_thresholds=calibrated_thresholds, default_conf=0.50)
    test_uniform.pop("per_image", None)
    test_calibrated.pop("per_image", None)

    holdout_samples, holdout_times = collect_split_predictions(
        model,
        img_dir=HOLDOUT_DIR / "images",
        lbl_dir=HOLDOUT_DIR / "labels",
        device=device,
        min_conf=0.25,
    )
    holdout_uniform = score_samples(holdout_samples, default_conf=0.50)
    holdout_calibrated = score_samples(holdout_samples, class_thresholds=calibrated_thresholds, default_conf=0.50)
    holdout_uniform["mean_infer_ms"] = round(float(np.mean(holdout_times)), 2) if holdout_times else 0.0
    holdout_calibrated["mean_infer_ms"] = holdout_uniform["mean_infer_ms"]

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if device.startswith("cuda")
        else 0.0
    )

    cpu_mean_ms = 0.0
    if run_cpu_bench:
        test_imgs = sorted((PROCESSED_DIR / "images" / "test").glob("*.jpg"))[:5]
        if test_imgs:
            model.predict(dummy, imgsz=640, conf=0.50, device="cpu", verbose=False)
            cpu_t = []
            for ip in test_imgs:
                t0 = time.perf_counter()
                model.predict(str(ip), imgsz=640, conf=0.50, iou=0.45, device="cpu", verbose=False)
                cpu_t.append((time.perf_counter() - t0) * 1000.0)
            cpu_mean_ms = round(float(np.mean(cpu_t)), 2)

    return {
        "weights": str(weights_path),
        "weights_size_mb": round(weights_path.stat().st_size / (1024**2), 2),
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
        "peak_gpu_vram_mb": peak_vram_mb,
        "mean_single_image_infer_ms": round(float(np.mean(test_times)), 2) if test_times else 0.0,
        "cpu_fallback_mean_ms": cpu_mean_ms,
        "val_calibrated_thresholds": calibrated_thresholds,
        "independent_test_ultralytics_val": val_map,
        "independent_test_conf50": test_uniform,
        "independent_test_calibrated": test_calibrated,
        "unseen_holdout_fridge_conf50": holdout_uniform,
        "unseen_holdout_fridge_calibrated": holdout_calibrated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare Fridge2Recipe-AI YOLO models.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "aimodel" / "weights" / "fridge2recipe_yolov8m_best.pt",
    )
    parser.add_argument("--compare", action="store_true", help="Benchmark candidate checkpoints side-by-side.")
    args = parser.parse_args()

    EVAL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.compare:
        candidates = [
            PROJECT_ROOT / "ml_models" / "smart-fridge-yolo11n" / "best.pt",
            PROJECT_ROOT / "ml_models" / "yolo" / "fruit_vegetable_yolov8m.pt",
            PROJECT_ROOT / "aimodel" / "weights" / "fridge2recipe_yolo26n_best.pt",
            PROJECT_ROOT / "aimodel" / "weights" / "backup_10cls_yolo11n_best.pt",
            PROJECT_ROOT / "aimodel" / "weights" / "fridge2recipe_yolo11n_best.pt",
            PROJECT_ROOT / "aimodel" / "weights" / "fridge2recipe_yolov8m_best.pt",
        ]
        results = {}
        for ckpt in candidates:
            if ckpt.is_file():
                label = ckpt.parent.name + "/" + ckpt.name
                results[label] = evaluate_single_model(ckpt, run_cpu_bench=True)
        out = PROJECT_ROOT / "aimodel" / "evaluation" / "model_comparison_report.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved comparison report -> {out}")
        for k, v in results.items():
            t50 = v["independent_test_conf50"]
            u50 = v["unseen_holdout_fridge_conf50"]
            map50 = v["independent_test_ultralytics_val"].get("mAP50", "-")
            print(
                f"{k}: mAP50={map50} | test@0.5 P={t50['precision']} R={t50['recall']} F1={t50['f1']} IoU={t50['mean_matched_iou']} | "
                f"holdout F1={u50['f1']} FP={u50['fp']} dups={u50['duplicate_overlaps']} | {v['mean_single_image_infer_ms']}ms VRAM={v['peak_gpu_vram_mb']}MB"
            )
    else:
        report = evaluate_single_model(args.weights, run_cpu_bench=True)
        EVAL_OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
