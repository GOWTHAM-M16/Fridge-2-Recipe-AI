"""Modular local AI vision, embedding, and LLM package for Fridge2Recipe-AI."""

from pathlib import Path

AIMODEL_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = AIMODEL_ROOT / "weights"
DATASETS_DIR = AIMODEL_ROOT / "datasets"
DEFAULT_TRAINED_WEIGHTS = WEIGHTS_DIR / "fridge2recipe_yolov8m_best.pt"

TARGET_10_CLASSES: tuple[str, ...] = (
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
)
TARGET_12_CLASSES: tuple[str, ...] = (
    *TARGET_10_CLASSES,
    "cabbage",
    "capsicum",
)

__all__ = [
    "AIMODEL_ROOT",
    "DATASETS_DIR",
    "DEFAULT_TRAINED_WEIGHTS",
    "TARGET_10_CLASSES",
    "TARGET_12_CLASSES",
    "WEIGHTS_DIR",
]
