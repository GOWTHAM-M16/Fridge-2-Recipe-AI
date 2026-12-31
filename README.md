# Fridge2Recipe-AI

Take a photo of your fridge, check the ingredients the scanner found and see what you can cook. Fridge2Recipe compares your confirmed ingredients and pantry staples with **131 recipes**. It also shows what you would need to buy.

## How it works

1. **Scan.** Upload a JPEG, PNG or WebP image, or take a photo with the camera.
2. **Review.** Correct a label, reject a detection or draw a box around a missed item. You can also add an ingredient by hand.
3. **Choose a dish.** Confirm the list, filter recipes by dietary preferences and compare missing ingredients.
4. **Cook.** Follow the instructions, set a timer and rate the recipe.

## Project guide

| Area | What to look at |
| --- | --- |
| [Frontend](frontend/src) | React, Vite and Tailwind CSS for scanning, reviewing ingredients and cooking |
| [API](backend/app) | FastAPI routes, input validation and recipe matching |
| [Data](backend/app/models) | SQLite and SQLAlchemy for accounts, scans, pantry items, recipes and ratings |
| [AI](backend/app/ai) | YOLO and OpenCV for detection, MiniLM and ChromaDB for recipe search, optional Qwen for cooking help |
| [Model development](aimodel) | Dataset preparation, detector training and evaluation |
| [Tests](tests) | Unit tests, integration tests and [sample fridge photos](tests/fixtures/fridge) |

[Architecture and data flow](docs/architecture.md) · [Recipe catalog](data/recipes/recipes_starter.json) · [Ingredient mapping](data/mappings/ingredient_classes.json)

## Run locally on Windows

Use Python 3.12, uv and Node.js with npm. Start in the repository root.

**Model files are stored separately.** For a live scanning demo, use the machine with the trained weights installed. Check the paths in [the environment template](.env.example). Gemini verification is optional and disabled by default.

### First installation

Skip this step if you already have a working environment. Keep your existing local settings and GPU packages.

```powershell
if (-not (Test-Path .env) -and -not (Test-Path backend/.env)) {
    Copy-Item .env.example .env
}
Push-Location backend
uv sync --locked
uv run --locked alembic upgrade head
Pop-Location
npm ci --prefix frontend
```

For a consistent login across restarts, set a unique `SECRET_KEY` in your local environment file. Keep secrets out of Git and the frontend.

### Start the app

Run each command in a separate PowerShell terminal at the repository root.

```powershell
.\scripts\start_backend.ps1
```

```powershell
.\scripts\start_frontend.ps1
```

Open [Fridge2Recipe](http://127.0.0.1:5173). Check [model readiness](http://127.0.0.1:8000/api/v1/health/models) before scanning. With preloading enabled, look for `yolo_loaded` and the number of recipes in `recipes_seeded`. The [API explorer](http://127.0.0.1:8000/docs) lists the available endpoints.

Try [this sample photo](tests/fixtures/fridge/test_fridge.jpg) to see how the review step works. A detector can miss partially hidden items or confuse similar foods. Confirm the visible ingredients before matching recipes.

## Tests

Run the full suite on a machine with the local model files installed.

```powershell
.\scripts\run_all_tests.ps1
```

For a frontend check without model weights, run `node --test tests/unit/test_bbox_coords.mjs tests/unit/test_recipe_images.mjs` and `npm run build --prefix frontend`.
