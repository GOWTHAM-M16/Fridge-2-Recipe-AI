"""Application-wide singleton registry for local AI models and concurrency controls."""

import asyncio
import logging

from app.ai import crop_classifier
from app.ai.gemini_verifier import GeminiVisionVerifier
from app.ai.llm_service import QwenCookingAssistant
from app.ai.local_vlm import LocalVLMVerifier
from app.ai.vector_store import RecipeVectorStore
from app.ai.yolo_detector import BaseIngredientDetector, YOLOv8IngredientDetector
from app.core.config import Settings
from app.models.recipe import Recipe

logger = logging.getLogger(__name__)


class AIRegistry:
    """Holds single-load AI models and async concurrency semaphores."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        crop_dir = crop_classifier.model_directory(settings.ML_MODELS_DIR)
        use_crops = crop_classifier.active(crop_dir)
        self.local_vlm = LocalVLMVerifier(
            model_dir=settings.SMOLVLM_MODEL_DIR,
            enabled=settings.SMOLVLM_ENABLED and not use_crops,
            allow_cpu=settings.SMOLVLM_ALLOW_CPU,
            max_verifications=settings.SMOLVLM_MAX_VERIFICATIONS,
        )
        detector = YOLOv8IngredientDetector(
            settings,
            local_vlm=self.local_vlm,
        )
        if use_crops:
            detector.crop_classifier = crop_classifier.CropClassifier(
                crop_dir, detector.class_mapping.supported_classes
            )
        self.detector: BaseIngredientDetector = detector
        self.vector_store = RecipeVectorStore(settings)
        self.llm = QwenCookingAssistant(settings)
        self.gemini = GeminiVisionVerifier(settings)
        self.vision_semaphore = asyncio.Semaphore(2)
        self.embedding_semaphore = asyncio.Semaphore(4)
        self.llm_semaphore = asyncio.Semaphore(1)
        self.gemini_semaphore = asyncio.Semaphore(2)

    def warm_up_vision(self) -> None:
        """Load YOLOv8 once during startup when weights are available."""
        try:
            self.detector.load_model()
            self.local_vlm.load_model()
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            logger.warning("YOLOv8 startup preload skipped/failed: %s", exc)

    def warm_up_embeddings(self, recipes: list[Recipe]) -> None:
        """Load all-MiniLM-L6-v2 once and incrementally sync missing ChromaDB embeddings."""
        try:
            self.vector_store.load_model()
            if recipes:
                self.vector_store.sync_recipes(recipes, force=False)
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            logger.warning("Embedding/ChromaDB startup preload skipped/failed: %s", exc)

    def warm_up_llm(self) -> None:
        """Load quantized Qwen2 GGUF once during startup if model file is present."""
        try:
            self.llm.load_model()
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            logger.warning("Qwen2 startup preload skipped/failed: %s", exc)
