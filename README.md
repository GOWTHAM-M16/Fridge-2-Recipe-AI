# Fridge2Recipe-AI

Local-first AI refrigerator ingredient scanner, interactive bounding-box verification workspace, and personalized recipe recommendation platform.

## Key Features

- **Secure Account & Preference Management**: Argon2id password hashing (`argon2-cffi`), JWT access/refresh tokens with persistent `jti` revocation (`revoked_tokens`), per-user resource authorization, and sliding-window rate limiting.
- **Refrigerator Image Scanning**: Upload JPEG/PNG/WebP images or capture live via browser camera (`ScannerPage`). Magic-byte verification, dimension guards, EXIF rotation normalization, and OpenCV preprocessing (`ImageProcessor`).
- **YOLOv8 Ingredient Detection**: Single-load `YOLOv8IngredientDetector` with configurable food class mapping ([ingredient_classes.json](file:///c:/Fridge-2-Recipe/data/mappings/ingredient_classes.json)), uncertain/container flags, unsupported class reporting, and clean adapter support for fine-tuned food models.
- **Interactive Bounding Box & OpenCV Crop Inspection**: Select, draw, move, resize, and delete bounding boxes on the rendered image (`InteractiveBBoxCanvas`); convert display pixels to original coordinates (`bboxCoords.js`) and crop/upscale via OpenCV for secondary region recognition (`/scans/{id}/crop-detect`).
- **Confirmed Inventory & Separate Pantry Staples**: Editable fridge inventory where only user-confirmed ingredients count as reliable stock; pantry staples stored separately in `pantry_items`.
- **Curated 115-Recipe Catalog & Deterministic Matching**: 50 Indian and 65 international recipes ([recipes_starter.json](file:///c:/Fridge-2-Recipe/data/recipes/recipes_starter.json)) with strict matching (`CAN_MAKE_NOW`, `ALTERNATIVE_RECIPE`, `ALMOST_READY`), dataset-backed substitutions, dietary filters (`vegetarian`, `vegan`, `gluten-free`, `dairy-free`, `high-protein`, `low-sugar`), and honest `"unavailable"` nutrition status when unverified.
- **Semantic Vector Search (`all-MiniLM-L6-v2` + ChromaDB)**: Persistent cosine-similarity index (`RecipeVectorStore`) with SHA-256 content-hash deduplication so embeddings are never regenerated redundantly on startup.
- **Local Quantized `Qwen2-1.5B-Instruct` (`llama.cpp`)**: Non-blocking grounded cooking guidance, substitutions, and Q&A (`/recipes/{id}/assist`) with output validation against confirmed inventory and graceful fallback when unavailable.
- **Hybrid Personalization & 1–5 Star Ratings**: Configurable hybrid ranking (`0.50 * ingredients + 0.30 * taste_similarity + 0.20 * historical_ratings`) with honest `cold_start_fallback` disclosure for new users.
- **Cook-Along Assistant**: Step-by-step progress tracking, auto-extracted cooking timers with Web Audio chime, ingredient prep checklist, completion logging, and post-cook rating.

---

## Architecture Overview

```text
React + Tailwind (frontend/)
   │  Axios + JWT Refresh Interceptor
   ▼
FastAPI Routers (backend/app/api/v1/)
   ├── Core Security, Rate Limiting & Telemetry Middleware (core/)
   ├── Domain Services (services/) ──► Repositories (repositories/) ──► SQLite (data/)
   └── Async Threadpool + Semaphores ──► Local AI Modules (ai/)
         ├── OpenCV + YOLOv8n (ml_models/yolo/)
         ├── SentenceTransformer all-MiniLM-L6-v2 + ChromaDB (data/chromadb/)
         └── Quantized Qwen2-1.5B-Instruct GGUF via llama.cpp (ml_models/llm/)
```

---

## Project Structure

```text
Fridge2Recipe-AI/
├── backend/
│   ├── alembic/                 # SQLite-safe batch migrations
│   ├── app/
│   │   ├── ai/                  # image_processor, yolo_detector, vector_store, llm_service, registry
│   │   ├── api/v1/              # auth, users, scans, pantry, recipes, recommendations, cook_along, health
│   │   ├── core/                # config, logging, exceptions, security, rate_limit, middleware
│   │   ├── db/                  # SQLAlchemy 2.0 base, SQLite PRAGMA setup, Alembic runner
│   │   ├── models/              # User, RevokedToken, FridgeScan, DetectedIngredient, PantryItem, Recipe, RecipeRating, UserRecipeActivity
│   │   ├── repositories/        # CRUD & aggregation queries isolated from services
│   │   ├── schemas/             # Pydantic v2 request/response contracts
│   │   └── services/            # auth, user, scan, inventory, matching, recipe, assistant, recommendation, cook_along
│   ├── .python-version          # Python 3.12
│   └── pyproject.toml           # uv project dependencies
├── frontend/
│   ├── public/recipes/          # Offline category illustrations (SVG)
│   └── src/
│       ├── api/                 # client, authApi, userApi, scanApi, inventoryApi, recipeApi, cookAlongApi
│       ├── components/          # AppLayout, ProtectedRoute, InteractiveBBoxCanvas, EditableInventoryPanel, RecipeCard, CookingAssistantPanel, StarRatingPanel
│       ├── context/             # AuthContext
│       ├── hooks/               # useAuth
│       ├── pages/               # Landing, Register, Login, Dashboard, Scanner, ScanResults, Recipes, RecipeDetail, CookAlong, Ratings, Profile, History
│       └── utils/               # bboxCoords.js
├── data/
│   ├── recipes/                 # recipes_starter.json (115 Indian + international recipes)
│   ├── mappings/                # ingredient_classes.json
│   └── chromadb/                # Persistent ChromaDB vector store
├── ml_models/                   # Local YOLOv8, MiniLM cache, and Qwen2 GGUF weights
├── storage/                     # User-isolated uploads and crops
├── tests/
│   ├── unit/                    # Python + JS unit tests
│   └── integration/             # Full backend, DB, AI, security, and E2E integration tests
├── .env.example
└── .gitignore
```

---

## Setup & Running Locally

### 1. Configure Environment

```powershell
Copy-Item .env.example .env
```

In production (`APP_ENV=production`), set `SECRET_KEY` to a random string of at least 32 characters. Never put backend secrets in `VITE_*` variables.

### 2. Backend Setup (`uv` + Python 3.12)

```powershell
cd backend
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`  
Health & model readiness: `GET /api/v1/health` and `GET /api/v1/health/models`

### 3. Frontend Setup (React + Vite + Tailwind)

```powershell
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`.

---

## Core API Endpoints (`/api/v1`)

| Domain | Endpoints |
| :--- | :--- |
| **Health** | `GET /health`, `GET /health/models` |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout` |
| **Users & Dashboard** | `GET /users/me`, `PATCH /users/me`, `POST /users/me/password`, `GET /users/me/dashboard`, `GET /users/me/scans`, `GET /users/me/ratings` |
| **Scans & BBoxes** | `POST /scans`, `GET /scans/{id}`, `GET /scans/{id}/image`, `POST /scans/{id}/crop-detect`, `POST/PATCH/DELETE /scans/{id}/ingredients` |
| **Inventory & Pantry** | `GET /scans/{id}/inventory`, `POST /scans/{id}/confirm`, `GET/POST/PATCH/DELETE /pantry` |
| **Recipes & Vector Search** | `GET /recipes`, `GET /recipes/search`, `POST /recipes/sync-embeddings`, `POST /recipes/match`, `GET /recipes/{id}`, `GET /recipes/{id}/similar`, `GET /recipes/{id}/match`, `POST /recipes/{id}/assist` |
| **Personalization & Ratings** | `POST /recommendations`, `POST /recipes/{id}/rate`, `POST /recipes/{id}/view`, `GET /ratings/me` |
| **Cook-Along** | `POST /cook-along/{id}/start`, `PATCH /cook-along/{id}/progress`, `POST /cook-along/{id}/complete`, `GET /cook-along/history` |

---

## Verification & Testing

```powershell
# JS coordinate math tests (from repository root)
node --test tests/unit/test_bbox_coords.mjs

# Backend lint + full unit & integration test suite (from backend/)
uv run ruff check app alembic ../tests
uv run pytest

# Frontend production build (from frontend/)
npm run build
```

---

## Development Phases

- [x] **Phase 1**: Project initialization and folder structure
- [x] **Phase 2**: FastAPI configuration and SQLite database
- [x] **Phase 3**: Authentication and authorization
- [x] **Phase 4**: React frontend and Tailwind dashboard
- [x] **Phase 5**: YOLOv8 image detection
- [x] **Phase 6**: Interactive bounding box selection and crop detection
- [x] **Phase 7**: Ingredient confirmation and inventory
- [x] **Phase 8**: Recipe dataset and ingredient matching
- [x] **Phase 9**: Sentence Transformers and ChromaDB
- [x] **Phase 10**: Qwen2 local inference
- [x] **Phase 11**: Personalized recommendation and ratings
- [x] **Phase 12**: Cook-along assistant
- [x] **Phase 13**: Security testing and performance optimization
- [x] **Phase 14**: Complete integration and documentation
