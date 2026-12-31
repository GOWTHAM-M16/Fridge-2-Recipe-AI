# How Fridge2Recipe uses a scan

A prediction is a suggestion. The user decides which ingredients enter the confirmed inventory. For example, if the scanner labels a red pepper as a tomato, the user can correct the label before searching for recipes.

## From photo to recipe

1. The [scanner](../frontend/src/pages/ScannerPage.jsx) sends a photo to FastAPI. The [image processor](../backend/app/ai/image_processor.py) checks the format and dimensions, applies the camera orientation and prepares the image for detection.
2. The [detector](../backend/app/ai/yolo_detector.py) combines predictions from the installed models and resolves overlapping boxes. Local crop verification can review ambiguous labels. Optional Gemini verification can send image data to an external service when enabled.
3. The [review screen](../frontend/src/pages/ScanResultsPage.jsx) lets the user correct, add, reject and confirm items. The [inventory service](../backend/app/services/inventory_service.py) keeps fridge items separate from pantry staples.
4. The [matching service](../backend/app/services/matching_service.py) compares ingredients against the catalog. The [recommendation service](../backend/app/services/recommendation_service.py) can also use preferences and ratings to rank dishes.
5. The [cook-along screen](../frontend/src/pages/CookAlongPage.jsx) tracks progress through a recipe. The optional local assistant answers questions using recipe and inventory information.

## Where the data lives

| Store | Purpose |
| --- | --- |
| [SQLite](../backend/app/models) | Stores user accounts, scans, ingredient decisions, pantry items, recipes and ratings. [Alembic](../backend/alembic/versions) manages schema changes. |
| [ChromaDB](../backend/app/ai/vector_store.py) | Stores recipe embeddings from MiniLM. Cosine similarity retrieves related dishes. Ingredient availability comes from the inventory and recipe records. |
| Local filesystem | Holds uploaded photos, cropped regions, model files and training datasets. These stay out of Git. |

## Local models

The [settings](../.env.example) define the model paths. The trained food detector defaults to `aimodel/weights/fridge2recipe_yolov8m_best.pt`. Additional produce, packaged food and open-vocabulary detectors can extend its coverage. A loaded detector alone does not confirm which weights are installed.

MiniLM supports semantic search. The optional Qwen cooking assistant uses a local GGUF file. Download the required weights and dependencies before an offline demo. To keep scans local, leave both `GEMINI_VISION_ENABLED` and `GEMINI_AUTO_ANALYZE_ON_SCAN` disabled.
