"""Stage 3 dataset preparation, remapping, deduplication, leakage guard, and quality audit."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_LVIS_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "raw" / "lvis_fruits_veg" / "extracted"
RAW_OID_EGG_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "raw" / "openimages_egg"
RAW_OID_PRODUCE_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "raw" / "openimages_produce"
RAW_MANUAL_FRIDGE_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "raw" / "manual_fridge_train"
TESTIMG_DIR = PROJECT_ROOT / "testimg"
PROCESSED_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "processed"
FRIDGE_HOLDOUT_DIR = PROJECT_ROOT / "aimodel" / "datasets" / "fridge_holdout_eval"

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
TARGET_TO_IDX = {name: i for i, name in enumerate(TARGET_CLASSES)}

# LVIS 63-class IDs mapped to canonical 12 classes (deduplicating case variants & adding bell pepper/capsicum)
LVIS_TO_TARGET_IDX = {
    1: TARGET_TO_IDX["apple"],
    6: TARGET_TO_IDX["banana"],
    8: TARGET_TO_IDX["capsicum"],  # bell pepper/capsicum
    11: TARGET_TO_IDX["broccoli"],
    14: TARGET_TO_IDX["carrot"],
    21: TARGET_TO_IDX["orange"],  # clementine
    24: TARGET_TO_IDX["cucumber"],  # cucumber/cuke
    35: TARGET_TO_IDX["tomato"],  # Tomato (duplicate case)
    40: TARGET_TO_IDX["orange"],  # mandarin orange
    43: TARGET_TO_IDX["onion"],
    44: TARGET_TO_IDX["orange"],  # orange/orange fruit
    52: TARGET_TO_IDX["potato"],
    59: TARGET_TO_IDX["tomato"],
}

# Visually verified real refrigerator images (assigned exclusively to train, zero leakage with holdout IMG1*)
MANUAL_TRAIN_FRIDGE_BOXES: dict[str, list[tuple[str, float, float, float, float]]] = {
    "assortment-healthy-food-fridge_23-2149022051.webp": [
        ("apple", 0.30, 0.08, 0.44, 0.175),
        ("apple", 0.44, 0.085, 0.60, 0.175),
        ("orange", 0.28, 0.255, 0.35, 0.335),
        ("orange", 0.29, 0.325, 0.39, 0.425),
        ("banana", 0.48, 0.225, 0.92, 0.425),
        ("potato", 0.365, 0.575, 0.46, 0.645),
        ("potato", 0.225, 0.595, 0.31, 0.665),
        ("potato", 0.28, 0.63, 0.38, 0.70),
        ("potato", 0.48, 0.58, 0.585, 0.66),
        ("potato", 0.38, 0.64, 0.49, 0.715),
        ("potato", 0.48, 0.64, 0.56, 0.70),
        ("apple", 0.375, 0.82, 0.525, 0.91),
        ("apple", 0.52, 0.81, 0.665, 0.90),
        ("apple", 0.405, 0.895, 0.56, 0.955),
        ("apple", 0.58, 0.89, 0.74, 0.955),
        ("broccoli", 0.67, 0.825, 0.87, 0.94),
    ],
    "assortment-healthy-food-fridge_23-2149022052.webp": [
        ("tomato", 0.225, 0.085, 0.36, 0.145),
        ("tomato", 0.36, 0.075, 0.495, 0.135),
        ("tomato", 0.23, 0.14, 0.36, 0.195),
        ("tomato", 0.36, 0.135, 0.495, 0.195),
        ("tomato", 0.495, 0.125, 0.615, 0.195),
        ("orange", 0.275, 0.29, 0.34, 0.36),
        ("orange", 0.28, 0.355, 0.39, 0.455),
        ("banana", 0.48, 0.26, 0.92, 0.46),
        ("cucumber", 0.225, 0.515, 0.32, 0.595),
        ("cucumber", 0.31, 0.54, 0.445, 0.61),
        ("cucumber", 0.22, 0.595, 0.315, 0.65),
        ("apple", 0.36, 0.855, 0.51, 0.95),
        ("apple", 0.51, 0.845, 0.655, 0.94),
        ("apple", 0.575, 0.93, 0.73, 0.995),
        ("apple", 0.39, 0.94, 0.555, 0.995),
        ("broccoli", 0.665, 0.86, 0.87, 0.975),
    ],
    "purple-fresh-vegetables-in-refrigerator.webp": [
        ("tomato", 0.30, 0.0, 0.38, 0.08),
        ("tomato", 0.34, 0.0, 0.43, 0.09),
        ("tomato", 0.43, 0.0, 0.49, 0.09),
        ("onion", 0.455, 0.17, 0.555, 0.345),
        ("onion", 0.50, 0.39, 0.59, 0.525),
        ("cucumber", 0.135, 0.73, 0.34, 0.895),
        ("cucumber", 0.135, 0.81, 0.355, 0.985),
        ("apple", 0.425, 0.71, 0.54, 0.85),
    ],
    "vegetable-compartment-of-the-refrigerator-full-of-fresh-vegetables-open-fridge-drawer-filled.webp": [
        ("tomato", 0.095, 0.415, 0.20, 0.585),
        ("tomato", 0.30, 0.51, 0.44, 0.705),
        ("tomato", 0.425, 0.455, 0.555, 0.635),
        ("tomato", 0.305, 0.675, 0.45, 0.91),
        ("tomato", 0.445, 0.59, 0.60, 0.805),
        ("onion", 0.585, 0.465, 0.715, 0.68),
        ("carrot", 0.575, 0.60, 0.735, 0.91),
        ("cucumber", 0.635, 0.255, 0.71, 0.39),
        ("cucumber", 0.665, 0.39, 0.715, 0.47),
    ],
}

# Strictly held-out real refrigerator evaluation set (NEVER seen during training or validation)
HOLDOUT_FRIDGE_BOXES: dict[str, list[tuple[str, float, float, float, float]]] = {
    "IMG1 (1).webp": [
        ("apple", 0.075, 0.21, 0.20, 0.30),
        ("apple", 0.20, 0.22, 0.305, 0.30),
        ("apple", 0.145, 0.31, 0.275, 0.395),
        ("apple", 0.085, 0.36, 0.215, 0.45),
        ("tomato", 0.31, 0.23, 0.435, 0.30),
        ("tomato", 0.435, 0.22, 0.56, 0.305),
        ("banana", 0.71, 0.345, 0.93, 0.45),
    ],
    "IMG1 (2).webp": [
        ("broccoli", 0.01, 0.16, 0.24, 0.27),
        ("broccoli", 0.40, 0.26, 0.61, 0.38),
        ("tomato", 0.195, 0.565, 0.315, 0.635),
        ("tomato", 0.095, 0.615, 0.20, 0.69),
        ("tomato", 0.20, 0.62, 0.295, 0.68),
        ("tomato", 0.155, 0.67, 0.255, 0.73),
        ("tomato", 0.05, 0.715, 0.145, 0.77),
        ("orange", 0.345, 0.615, 0.445, 0.69),
        ("orange", 0.455, 0.665, 0.565, 0.74),
        ("carrot", 0.505, 0.64, 0.74, 0.745),
        ("cucumber", 0.71, 0.77, 0.945, 0.90),
    ],
    "IMG1 (3).webp": [
        ("egg", 0.21, 0.0, 0.27, 0.045),
        ("egg", 0.27, 0.0, 0.33, 0.045),
        ("egg", 0.33, 0.0, 0.395, 0.045),
        ("egg", 0.395, 0.0, 0.465, 0.045),
        ("onion", 0.57, 0.155, 0.665, 0.25),
        ("cucumber", 0.38, 0.21, 0.50, 0.25),
        ("tomato", 0.325, 0.295, 0.41, 0.39),
        ("tomato", 0.405, 0.32, 0.505, 0.42),
        ("carrot", 0.51, 0.255, 0.67, 0.42),
        ("cucumber", 0.23, 0.31, 0.33, 0.40),
        ("apple", 0.115, 0.525, 0.23, 0.60),
        ("apple", 0.195, 0.565, 0.29, 0.675),
        ("apple", 0.305, 0.57, 0.40, 0.68),
        ("apple", 0.105, 0.695, 0.225, 0.82),
        ("apple", 0.225, 0.71, 0.34, 0.83),
        ("apple", 0.335, 0.695, 0.455, 0.825),
        ("broccoli", 0.70, 0.525, 0.84, 0.60),
    ],
    "IMG1 (4).webp": [
        ("banana", 0.065, 0.22, 0.34, 0.39),
        ("broccoli", 0.28, 0.21, 0.535, 0.375),
        ("tomato", 0.53, 0.27, 0.745, 0.345),
        ("tomato", 0.76, 0.265, 0.93, 0.31),
        ("orange", 0.395, 0.345, 0.50, 0.40),
        ("egg", 0.66, 0.38, 0.755, 0.475),
        ("egg", 0.755, 0.38, 0.845, 0.475),
        ("egg", 0.845, 0.38, 0.935, 0.475),
        ("carrot", 0.35, 0.71, 0.51, 0.785),
        ("orange", 0.59, 0.79, 0.94, 0.94),
    ],
}


def compute_box_iou(a: tuple[int, float, float, float, float], b: tuple[int, float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-8, a[3] * a[4] + b[3] * b[4] - inter)
    return inter / union


def parse_and_clean_yolo_labels(
    label_path: Path,
    *,
    class_map: dict[int, int] | None,
    audit: dict[str, int],
) -> list[tuple[int, float, float, float, float]]:
    """Parse YOLO labels, remap class IDs, validate bounds, and dedupe intra-image boxes."""
    cleaned: list[tuple[int, float, float, float, float]] = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            audit["invalid_malformed_lines"] += 1
            continue
        try:
            raw_cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            audit["invalid_malformed_lines"] += 1
            continue

        if class_map is not None:
            if raw_cls not in class_map:
                audit["ignored_non_target_boxes"] += 1
                continue
            cls_id = class_map[raw_cls]
        else:
            cls_id = raw_cls
            if cls_id < 0 or cls_id >= len(TARGET_CLASSES):
                audit["invalid_class_boxes"] += 1
                continue

        # Convert center -> corners, reject wildly invalid coords, clip subtle floating overshoot
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0
        if bw <= 0.0 or bh <= 0.0 or x2 <= 0.0 or y2 <= 0.0 or x1 >= 1.0 or y1 >= 1.0:
            audit["invalid_oob_boxes"] += 1
            continue
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        nbw = x2 - x1
        nbh = y2 - y1
        if nbw < 0.015 or nbh < 0.015:
            audit["invalid_tiny_boxes"] += 1
            continue

        cand = (cls_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, nbw, nbh)
        is_dup = any(
            existing[0] == cand[0] and compute_box_iou(existing, cand) >= 0.88
            for existing in cleaned
        )
        if is_dup:
            audit["deduped_intra_image_boxes"] += 1
            continue
        cleaned.append(cand)
    return cleaned


def image_fingerprints(img_path: Path) -> tuple[str, str] | None:
    """Return `(sha256_hex, dhash64_hex)` after verifying image decoding and non-trivial dimensions."""
    raw = img_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    h, w = arr.shape[:2]
    if min(h, w) < 32:
        return None
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = "".join("1" if bit else "0" for bit in diff.flatten())
    return sha, f"{int(bits, 2):016x}"


def gather_lvis_split(split_name: str, audit: dict[str, int]) -> list[dict]:
    """Scan raw LVIS split cleanly (skipping __MACOSX junk & orphan labels)."""
    if split_name == "test":
        img_dir = RAW_LVIS_DIR / "test"
        lbl_dir = RAW_LVIS_DIR / "test"
    elif split_name == "val":
        img_dir = RAW_LVIS_DIR / "val" / "val"
        lbl_dir = RAW_LVIS_DIR / "val"
    else:
        img_dir = RAW_LVIS_DIR / "train" / "train"
        lbl_dir = RAW_LVIS_DIR / "train"

    items: list[dict] = []
    # Build stem -> image lookup ignoring __MACOSX / ._ files
    img_by_stem: dict[str, Path] = {}
    for p in img_dir.iterdir():
        if not p.is_file() or p.name.startswith("._"):
            continue
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            img_by_stem[p.stem] = p

    lbl_files = [
        p for p in lbl_dir.iterdir()
        if p.is_file() and p.suffix == ".txt" and not p.name.startswith("._")
    ]
    for lp in sorted(lbl_files):
        ip = img_by_stem.get(lp.stem)
        if ip is None:
            audit["orphan_labels_skipped"] += 1
            continue
        boxes = parse_and_clean_yolo_labels(lp, class_map=LVIS_TO_TARGET_IDX, audit=audit)
        if not boxes:
            audit["empty_target_images_skipped"] += 1
            continue
        items.append(
            {
                "img_path": ip,
                "boxes": boxes,
                "source": f"lvis_{split_name}",
                "stem": f"lvis_{split_name}_{lp.stem}",
            }
        )
    return items


def gather_oid_egg_split(split_name: str, audit: dict[str, int]) -> list[dict]:
    img_dir = RAW_OID_EGG_DIR / split_name / "images"
    lbl_dir = RAW_OID_EGG_DIR / split_name / "labels"
    items: list[dict] = []
    egg_map = {0: TARGET_TO_IDX["egg"]}
    for ip in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            audit["orphan_images_skipped"] += 1
            continue
        boxes = parse_and_clean_yolo_labels(lp, class_map=egg_map, audit=audit)
        if not boxes:
            audit["empty_target_images_skipped"] += 1
            continue
        items.append(
            {
                "img_path": ip,
                "boxes": boxes,
                "source": f"oid_egg_{split_name}",
                "stem": f"oidegg_{split_name}_{ip.stem}",
            }
        )
    return items


def gather_oid_produce_split(split_name: str, audit: dict[str, int]) -> list[dict]:
    img_dir = RAW_OID_PRODUCE_DIR / split_name / "images"
    lbl_dir = RAW_OID_PRODUCE_DIR / split_name / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return []
    items: list[dict] = []
    for ip in sorted(img_dir.glob("*.jpg")):
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            audit["orphan_images_skipped"] += 1
            continue
        boxes = parse_and_clean_yolo_labels(lp, class_map=None, audit=audit)
        if not boxes:
            audit["empty_target_images_skipped"] += 1
            continue
        items.append(
            {
                "img_path": ip,
                "boxes": boxes,
                "source": f"oid_produce_{split_name}",
                "stem": f"oidprod_{split_name}_{ip.stem}",
            }
        )
    return items


def select_balanced_train(lvis_train: list[dict], seed: int = 42) -> list[dict]:
    """Select balanced multi-class LVIS training images prioritizing rarer classes & clean scenes."""
    rng = random.Random(seed)
    # Skip extreme supermarket pile scenes (>35 overlapping tiny boxes) that bias crowd confusions
    filtered_train = [it for it in lvis_train if len(it["boxes"]) <= 35]
    by_rare_cls: dict[int, list[dict]] = defaultdict(list)
    for item in filtered_train:
        classes_in_img = {b[0] for b in item["boxes"]}
        for cid in classes_in_img:
            by_rare_cls[cid].append(item)

    rarity_order = sorted(by_rare_cls.keys(), key=lambda c: len(by_rare_cls[c]))
    selected_map: dict[str, dict] = {}
    class_img_counts: dict[int, int] = defaultdict(int)

    caps = {
        TARGET_TO_IDX["cucumber"]: 600,
        TARGET_TO_IDX["capsicum"]: 480,
        TARGET_TO_IDX["potato"]: 450,
        TARGET_TO_IDX["onion"]: 420,
        TARGET_TO_IDX["broccoli"]: 360,
        TARGET_TO_IDX["tomato"]: 360,
        TARGET_TO_IDX["carrot"]: 360,
        TARGET_TO_IDX["apple"]: 360,
        TARGET_TO_IDX["orange"]: 380,
        TARGET_TO_IDX["banana"]: 240,
    }
    for cid in rarity_order:
        pool = list(by_rare_cls[cid])
        pool.sort(key=lambda it: (-len({b[0] for b in it["boxes"]}), len(it["boxes"]), rng.random()))
        cap = caps.get(cid, 360)
        for item in pool:
            if class_img_counts[cid] >= cap:
                break
            key = item["stem"]
            if key in selected_map:
                continue
            selected_map[key] = item
            for c_in in {b[0] for b in item["boxes"]}:
                class_img_counts[c_in] += 1

    return list(selected_map.values())


def select_balanced_val(lvis_val: list[dict], *, potato_test_ids: set[str], seed: int = 42) -> list[dict]:
    """Select balanced validation set across LVIS produce classes excluding any potato test transfers."""
    rng = random.Random(seed)
    by_cls: dict[int, list[dict]] = defaultdict(list)
    for item in lvis_val:
        if item["stem"] in potato_test_ids:
            continue
        for cid in {b[0] for b in item["boxes"]}:
            by_cls[cid].append(item)

    selected_map: dict[str, dict] = {}
    class_img_counts: dict[int, int] = defaultdict(int)
    for cid in sorted(by_cls.keys(), key=lambda c: len(by_cls[c])):
        pool = list(by_cls[cid])
        rng.shuffle(pool)
        pool.sort(key=lambda it: -len({b[0] for b in it["boxes"]}))
        for item in pool:
            if class_img_counts[cid] >= 48:
                break
            if item["stem"] in selected_map:
                continue
            selected_map[item["stem"]] = item
            for c_in in {b[0] for b in item["boxes"]}:
                class_img_counts[c_in] += 1
    return list(selected_map.values())


def export_split(
    split_name: str,
    candidates: list[dict],
    seen_sha: set[str],
    seen_dhash: set[str],
    audit: dict[str, int],
) -> dict:
    img_out_dir = PROCESSED_DIR / "images" / split_name
    lbl_out_dir = PROCESSED_DIR / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "boxes": 0, "boxes_per_class": defaultdict(int), "images_per_class": defaultdict(int)}
    for item in candidates:
        fp = image_fingerprints(item["img_path"])
        if fp is None:
            audit["corrupt_or_small_images_skipped"] += 1
            continue
        sha, dhash = fp
        if sha in seen_sha or dhash in seen_dhash:
            audit["duplicate_images_removed"] += 1
            continue
        seen_sha.add(sha)
        seen_dhash.add(dhash)

        out_img = img_out_dir / f"{item['stem']}.jpg"
        out_lbl = lbl_out_dir / f"{item['stem']}.txt"
        # Re-encode cleanly if webp/png or copy jpg
        if item["img_path"].suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copy2(item["img_path"], out_img)
        else:
            im = cv2.imread(str(item["img_path"]))
            cv2.imwrite(str(out_img), im, [cv2.IMWRITE_JPEG_QUALITY, 95])

        lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in item["boxes"]]
        out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        stats["images"] += 1
        seen_cls = set()
        for cid, *_ in item["boxes"]:
            cname = TARGET_CLASSES[cid]
            stats["boxes"] += 1
            stats["boxes_per_class"][cname] += 1
            seen_cls.add(cname)
        for cname in seen_cls:
            stats["images_per_class"][cname] += 1

    return {
        "images": stats["images"],
        "boxes": stats["boxes"],
        "boxes_per_class": dict(sorted(stats["boxes_per_class"].items())),
        "images_per_class": dict(sorted(stats["images_per_class"].items())),
    }


def export_holdout_fridge_eval() -> None:
    (FRIDGE_HOLDOUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (FRIDGE_HOLDOUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    for fname, box_list in HOLDOUT_FRIDGE_BOXES.items():
        src = TESTIMG_DIR / fname
        dest_img = FRIDGE_HOLDOUT_DIR / "images" / fname
        if src.is_file():
            shutil.copy2(src, dest_img)
        if dest_img.is_file():
            lines = []
            for cname, x1, y1, x2, y2 in box_list:
                cid = TARGET_TO_IDX[cname]
                lines.append(f"{cid} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {(x2-x1):.6f} {(y2-y1):.6f}")
            (FRIDGE_HOLDOUT_DIR / "labels" / f"{Path(fname).stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )


def main() -> None:
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    audit: dict[str, int] = defaultdict(int)
    print("Auditing LVIS raw splits...")
    lvis_test = gather_lvis_split("test", audit)
    lvis_val = gather_lvis_split("val", audit)
    lvis_train = gather_lvis_split("train", audit)

    print("Auditing OpenImages Egg splits...")
    egg_test = gather_oid_egg_split("test", audit)
    egg_val = gather_oid_egg_split("val", audit)
    egg_train = gather_oid_egg_split("train", audit)

    print("Auditing OpenImages Produce (Cabbage/Capsicum/Orange/Potato) splits...")
    oid_prod_test = gather_oid_produce_split("test", audit)
    oid_prod_val = gather_oid_produce_split("val", audit)
    oid_prod_train = gather_oid_produce_split("train", audit)

    # Ensure TEST split includes all 12 classes cleanly while keeping balanced potato images in VAL
    potato_cid = TARGET_TO_IDX["potato"]
    potato_candidates = [it for it in lvis_val if any(b[0] == potato_cid for b in it["boxes"])]
    potato_test_picks = potato_candidates[:20]
    potato_test_ids = {it["stem"] for it in potato_test_picks}

    val_lvis_curated = select_balanced_val(lvis_val, potato_test_ids=potato_test_ids)
    train_lvis_curated = select_balanced_train(lvis_train)

    # Manually annotated refrigerator scenes (placed strictly in train, non-overlapping with holdout IMG1*)
    manual_fridge_train = []
    for fname, box_list in MANUAL_TRAIN_FRIDGE_BOXES.items():
        ip = TESTIMG_DIR / fname
        if not ip.is_file():
            ip = RAW_MANUAL_FRIDGE_DIR / f"fridge_{Path(fname).stem}.jpg"
        if not ip.is_file():
            continue
        boxes = [
            (TARGET_TO_IDX[cname], (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1)
            for cname, x1, y1, x2, y2 in box_list
        ]
        manual_fridge_train.append(
            {
                "img_path": ip,
                "boxes": boxes,
                "source": "manual_fridge",
                "stem": f"fridge_{Path(fname).stem}",
            }
        )

    # Deduplicate in priority order: test -> val -> train (guarantees ZERO split leakage)
    seen_sha: set[str] = set()
    seen_dhash: set[str] = set()

    test_stats = export_split(
        "test", lvis_test + potato_test_picks + egg_test + oid_prod_test, seen_sha, seen_dhash, audit
    )
    val_stats = export_split(
        "val", val_lvis_curated + egg_val + oid_prod_val, seen_sha, seen_dhash, audit
    )
    train_stats = export_split(
        "train",
        train_lvis_curated + egg_train + oid_prod_train + manual_fridge_train,
        seen_sha,
        seen_dhash,
        audit,
    )

    export_holdout_fridge_eval()

    data_yaml = {
        "path": str(PROCESSED_DIR.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(TARGET_CLASSES),
        "names": {i: name for i, name in enumerate(TARGET_CLASSES)},
    }
    import yaml

    (PROCESSED_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    quality_report = {
        "target_classes": TARGET_CLASSES,
        "raw_sources": {
            "lvis_fruits_veg": {
                "path": str(RAW_LVIS_DIR),
                "license": "MIT / Apache-2.0 (LVIS / Siddhanxt)",
            },
            "openimages_v7_egg": {
                "path": str(RAW_OID_EGG_DIR),
                "license": "CC-BY-4.0 / CC-BY-2.0 (Google Open Images V7 /m/033cnk)",
            },
            "openimages_v7_produce": {
                "path": str(RAW_OID_PRODUCE_DIR),
                "license": "CC-BY-4.0 / CC-BY-2.0 (Google Open Images V7 /m/0fbw6 cabbage, /m/0jg57 bell pepper, /m/0cyhj_ orange, /m/05vtc potato)",
            },
            "manual_fridge_scenes": {
                "train_count": len(manual_fridge_train),
                "holdout_eval_count": len(HOLDOUT_FRIDGE_BOXES),
            },
        },
        "cleanup_and_leakage_audit": dict(sorted(audit.items())),
        "splits": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
        },
    }
    (PROCESSED_DIR / "dataset_quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
    print(json.dumps(quality_report, indent=2))


if __name__ == "__main__":
    main()
