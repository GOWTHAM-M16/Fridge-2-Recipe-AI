# Fridge2Recipe-AI Architecture

## Overview
Fridge2Recipe-AI is a local-first AI culinary and refrigerator ingredient intelligence platform designed to operate offline without mandatory external API keys once dependencies and model weights are installed.

## Technology Stack
- **Frontend:** React.js, Tailwind CSS, Vite, React Router, Axios
- **Backend API:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, Argon2id + JWT
- **Computer Vision:** Multi-tier local vision engine combining 12-class fine-tuned YOLOv8m (`fridge2recipe_yolov8m_best.pt`), 63-class produce YOLOv8m (`fruit_vegetable_yolov8m.pt`), 30-class Smart-Fridge YOLO11n (`best.pt`), and optional open-vocabulary YOLOE-11m (`yoloe-11m-seg.pt` + offline `yoloe_food_pe.pt`), with optional Gemini Vision full-scan verification (`gemini-3.1-flash-lite`) when API-key assisted
- **Embeddings & Retrieval:** Sentence Transformers (`all-MiniLM-L6-v2`) + ChromaDB
- **Local Language Assistant:** Qwen2-1.5B-Instruct (4-bit GGUF via `llama-cpp-python`), grounded strictly in user-confirmed inventory and structured recipe data
- **Relational Persistence:** SQLite with foreign keys, WAL mode, and anonymized (`detection_feedback`) correction telemetry

## End-to-End Detection & Recommendation Workflow
```
Image Upload / Camera
  -> OpenCV Image Preprocessing (EXIF orientation, RGB float normalization, bounded resize)
  -> Multi-Model Local Detection (12-class Core + 63-class Produce + 30-class Fridge + Open-Vocab YOLOE)
  -> Strict NMS + Overlap Suppression & Optional Gemini Vision Verification
  -> Ingredient Verification (`Detected` / `Needs Verification` / `User Confirmed` / `Rejected`)
  -> Confirmed Inventory (SQLite, isolated from Rejected & Unverified predictions)
  -> Structured Recipe Matching + ChromaDB Semantic Similarity
  -> Personalized Hybrid Recommendations + Local Qwen2-1.5B Cooking Assistant
```

## Supported Food Categories
Broad coverage across fruits, vegetables, leafy greens & herbs, eggs, dairy (`milk`, `cheese`, `butter`, `yogurt`, `paneer`), proteins (`chicken`, `meat`, `fish`, `shrimp`, `tofu`), bakery, and condiments/beverages (`apple`, `avocado`, `banana`, `beetroot`, `bell pepper`, `broccoli`, `cabbage`, `carrot`, `cauliflower`, `cucumber`, `eggplant`, `garlic`, `ginger`, `green onion`, `lemon`, `lettuce`, `mushroom`, `onion`, `orange`, `potato`, `radish`, `spinach`, `strawberry`, `tomato`, `zucchini`, etc.)

Plus manual inventory addition, region crop re-analysis (`POST /api/v1/scans/{scan_id}/crop-detect`), image rescanning (`POST /api/v1/scans/{scan_id}/rescan`), and separate pantry staples.
