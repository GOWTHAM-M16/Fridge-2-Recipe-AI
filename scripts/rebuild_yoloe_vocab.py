"""Offline builder for `ml_models/yolo/yoloe_food_pe.pt` using local `mobileclip_blt.ts` text embeddings.

Backs up existing PE weights before writing an expanded, non-redundant Standard Culinary Noun vocabulary
covering Fruits, Vegetables, Leafy Greens & Herbs, Dairy & Eggs, Proteins, and Packaged Foods.
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str((PROJECT_ROOT / "ml_models" / "yolo" / ".ultralytics").resolve()),
)

from ultralytics import YOLOE

YOLOE_WEIGHTS = PROJECT_ROOT / "ml_models" / "candidates" / "yoloe-11m-seg.pt"
MOBILECLIP_DIR = PROJECT_ROOT / "ml_models" / "candidates"
PE_OUTPUT_PATH = PROJECT_ROOT / "ml_models" / "yolo" / "yoloe_food_pe.pt"
BACKUP_DIR = PROJECT_ROOT / "ml_models" / "yolo" / "backup"

STANDARD_FOOD_VOCABULARY: list[str] = [
    # Fruits
    "apple",
    "banana",
    "orange",
    "lemon",
    "lime",
    "grapefruit",
    "pomegranate",
    "cantaloupe",
    "watermelon",
    "papaya",
    "guava",
    "pineapple",
    "mango",
    "pear",
    "peach",
    "plum",
    "grapes",
    "strawberry",
    "blueberry",
    "cherry",
    "kiwi",
    "avocado",
    "coconut",
    # Vegetables
    "tomato",
    "cherry tomato",
    "red bell pepper",
    "green bell pepper",
    "yellow bell pepper",
    "chili pepper",
    "cucumber",
    "zucchini",
    "eggplant",
    "corn",
    "pumpkin",
    "okra",
    "peas",
    "green beans",
    "broccoli",
    "cauliflower",
    "cabbage",
    "red cabbage",
    "brussels sprouts",
    "radish",
    "beetroot",
    "turnip",
    "parsnip",
    "carrot",
    "potato",
    "sweet potato",
    "onion",
    "red onion",
    "garlic",
    "ginger",
    "mushroom",
    "leek",
    "celery",
    # Leafy greens & herbs
    "lettuce",
    "spinach",
    "kale",
    "parsley",
    "cilantro",
    "mint",
    "curry leaves",
    "green onion",
    # Dairy & Eggs
    "egg",
    "egg carton",
    "milk carton",
    "milk bottle",
    "yogurt",
    "butter",
    "cheese",
    "paneer",
    "tofu",
    # Proteins
    "raw chicken",
    "raw meat",
    "fish",
    "shrimp",
    "sausage",
    # Bread & Packaged containers
    "bread",
    "juice bottle",
    "ketchup bottle",
    "mustard bottle",
    "mayonnaise jar",
    "sauce bottle",
    "jam jar",
    "pickles jar",
    "jar",
    "food container",
    "bowl",
]


def main() -> None:
    if not YOLOE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing YOLOE weights at {YOLOE_WEIGHTS}")
    if not (MOBILECLIP_DIR / "mobileclip_blt.ts").is_file():
        raise FileNotFoundError(f"Missing offline mobileclip_blt.ts in {MOBILECLIP_DIR}")

    if PE_OUTPUT_PATH.is_file():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_DIR / f"yoloe_food_pe_backup_{stamp}.pt"
        shutil.copy2(PE_OUTPUT_PATH, backup_path)
        print(f"Backed up existing PE -> {backup_path}")

    import torch

    prev_cwd = os.getcwd()
    os.chdir(str(MOBILECLIP_DIR))
    try:
        model = YOLOE(str(YOLOE_WEIGHTS))
        pe = model.get_text_pe(STANDARD_FOOD_VOCABULARY)
    finally:
        os.chdir(prev_cwd)

    torch.save({"vocab": STANDARD_FOOD_VOCABULARY, "pe": pe.cpu()}, PE_OUTPUT_PATH)
    print(f"Saved offline YOLOE PE ({len(STANDARD_FOOD_VOCABULARY)} classes, shape={tuple(pe.shape)}) -> {PE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
