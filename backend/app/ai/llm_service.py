"""Grounded Qwen2-1.5B-Instruct local inference service via llama.cpp."""

import json
import logging
import re
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any

from app.core.config import Settings
from app.models.recipe import Recipe
from app.models.user import User
from app.schemas.recipe import RecipeMatchResponse

logger = logging.getLogger(__name__)

CALORIE_FABRICATION_RE = re.compile(
    r"\b\d{2,4}\s*(?:kcal|calories|cal|grams?\s+of\s+(?:protein|carbs|fat|sugar))\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class GroundedAssistantContext:
    """Strict factual context passed to Qwen2-1.5B-Instruct."""

    recipe: Recipe
    match_info: RecipeMatchResponse
    confirmed_ingredients: list[str]
    user: User
    mode: str
    question: str | None = None


@dataclass(slots=True)
class GroundedLLMResult:
    """Validated structured response from local Qwen2 or honest fallback."""

    llm_available: bool
    model_name: str
    summary: str
    step_guidance: list[str]
    substitution_advice: list[str]
    answer: str | None
    grounding_warnings: list[str]
    generation_ms: float


def validate_grounded_output(
    *,
    raw_payload: dict[str, Any],
    context: GroundedAssistantContext,
) -> tuple[dict[str, Any], list[str]]:
    """Verify LLM output does not invent missing ingredients or fake nutrition values."""
    warnings: list[str] = []
    missing_lower = [m.strip().lower() for m in context.match_info.missing_ingredients]
    nutrition_unavailable = context.recipe.nutrition is None

    def _sanitize_text(text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return cleaned

        # Guard against claiming a missing ingredient is already available.
        for missing_item in missing_lower:
            pattern = re.compile(
                rf"\b(?:you\s+(?:already\s+)?have|available\s+in\s+your\s+fridge)\b[^.]*\b{re.escape(missing_item)}\b",
                re.IGNORECASE,
            )
            if pattern.search(cleaned):
                cleaned = pattern.sub(
                    f"[Corrected: {missing_item} is missing from confirmed inventory]",
                    cleaned,
                )
                warnings.append(
                    f"Corrected ungrounded availability claim for missing item '{missing_item}'."
                )

        # Guard against inventing nutrition figures when dataset marks nutrition unavailable.
        if nutrition_unavailable and CALORIE_FABRICATION_RE.search(cleaned):
            cleaned = CALORIE_FABRICATION_RE.sub("[nutrition data unavailable]", cleaned)
            warnings.append("Removed unverified nutrition numbers because dataset nutrition is unavailable.")

        return cleaned

    summary = _sanitize_text(str(raw_payload.get("summary", "")))
    answer_raw = raw_payload.get("answer")
    answer = _sanitize_text(str(answer_raw)) if answer_raw else None

    steps_raw = raw_payload.get("step_guidance")
    if isinstance(steps_raw, list) and steps_raw:
        step_guidance = [_sanitize_text(str(s)) for s in steps_raw if str(s).strip()]
    else:
        step_guidance = list(context.recipe.instructions)

    subs_raw = raw_payload.get("substitution_advice")
    dataset_subs = [
        f"{s.missing_ingredient} -> {s.substitute_with} (confirmed available in your inventory)"
        for s in context.match_info.substitutions_available
    ]
    if isinstance(subs_raw, list) and subs_raw:
        substitution_advice = [_sanitize_text(str(s)) for s in subs_raw if str(s).strip()]
    else:
        substitution_advice = dataset_subs

    return (
        {
            "summary": summary,
            "step_guidance": step_guidance,
            "substitution_advice": substitution_advice,
            "answer": answer,
        },
        warnings,
    )


def build_deterministic_fallback(
    context: GroundedAssistantContext,
    *,
    reason: str,
    generation_ms: float = 0.0,
) -> GroundedLLMResult:
    """Honest deterministic cooking summary when local LLM weights are unavailable."""
    match = context.match_info
    if match.match_status == "CAN_MAKE_NOW":
        summary = (
            f"You have all required ingredients confirmed to prepare {context.recipe.name} "
            f"({context.recipe.prep_time_minutes + context.recipe.cook_time_minutes} min total)."
        )
    elif match.match_status == "ALTERNATIVE_RECIPE":
        subs = ", ".join(
            f"{s.substitute_with} for {s.missing_ingredient}"
            for s in match.substitutions_available
        )
        summary = f"You can adapt {context.recipe.name} using confirmed substitutions: {subs}."
    else:
        summary = (
            f"{context.recipe.name} matches {len(match.matched_ingredients)} confirmed ingredients "
            f"and is missing: {', '.join(match.missing_ingredients)}."
        )

    sub_advice = [
        f"Use {s.substitute_with} in place of {s.missing_ingredient} (available in inventory)."
        for s in match.substitutions_available
    ]
    if not sub_advice and match.missing_ingredients:
        sub_advice = [
            f"Missing {m}: no confirmed substitute detected in your current inventory."
            for m in match.missing_ingredients
        ]

    answer = None
    if context.question:
        answer = (
            f"Local Qwen2 model unavailable ({reason}). Based strictly on the recipe: "
            f"{summary} Steps: {' '.join(context.recipe.instructions[:2])}"
        )

    return GroundedLLMResult(
        llm_available=False,
        model_name=context.recipe.id if False else "fallback-deterministic",
        summary=summary,
        step_guidance=list(context.recipe.instructions),
        substitution_advice=sub_advice,
        answer=answer,
        grounding_warnings=[f"Local LLM unavailable: {reason}"],
        generation_ms=generation_ms,
    )


class QwenCookingAssistant:
    """Thread-safe local Qwen2-1.5B-Instruct inference adapter backed by llama-cpp-python."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_path = settings.LLM_MODEL_PATH
        self._llm = None
        self._load_lock = Lock()
        self._infer_lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    def load_model(self) -> bool:
        """Load quantized Qwen2 GGUF once if model file exists; return True if ready."""
        if self._llm is not None:
            return True
        if not self.model_path.is_file():
            logger.info("Qwen2 GGUF model file not found at %s", self.model_path)
            return False
        with self._load_lock:
            if self._llm is not None:
                return True
            from llama_cpp import Llama

            logger.info("Loading local Qwen2 GGUF from %s", self.model_path)
            self._llm = Llama(
                model_path=str(self.model_path),
                n_ctx=self.settings.LLM_N_CTX,
                n_threads=self.settings.LLM_N_THREADS,
                n_gpu_layers=self.settings.LLM_N_GPU_LAYERS,
                verbose=False,
            )
            logger.info("Qwen2-1.5B-Instruct GGUF loaded successfully.")
            return True

    def unload_model(self) -> None:
        """Release Qwen2 GGUF context from host RAM/VRAM safely."""
        with self._load_lock:
            self._llm = None

    def _build_messages(self, context: GroundedAssistantContext) -> list[dict[str, str]]:
        recipe = context.recipe
        match = context.match_info
        ingredients_text = "; ".join(
            f"{i.get('name')} ({i.get('quantity')} {i.get('unit')})"
            for i in (recipe.ingredients or [])
        )
        steps_text = "\n".join(
            f"{idx + 1}. {step}" for idx, step in enumerate(recipe.instructions or [])
        )
        dataset_subs = [
            f"{s.missing_ingredient} -> {s.substitute_with}"
            for s in match.substitutions_available
        ]

        system_prompt = (
            "You are Fridge2Recipe-AI's grounded local cooking assistant. "
            "Strictly obey ALL factual constraints:\n"
            "1. NEVER claim any missing ingredient is available.\n"
            "2. NEVER invent calorie or nutrition figures (especially when nutrition is unavailable).\n"
            "3. Only refer to ingredients and steps from the provided recipe.\n"
            "4. Respond strictly as valid JSON with keys: "
            '"summary" (string), "step_guidance" (array of strings), '
            '"substitution_advice" (array of strings), "answer" (string or null).'
        )

        user_prompt = (
            f"Mode: {context.mode}\n"
            f"Recipe: {recipe.name} ({recipe.cuisine} {recipe.category}, "
            f"prep {recipe.prep_time_minutes}m, cook {recipe.cook_time_minutes}m)\n"
            f"Dietary tags: {', '.join(recipe.dietary_tags or []) or 'none'}\n"
            f"Nutrition status: {'available' if recipe.nutrition else 'unavailable'}\n"
            f"Recipe ingredients: {ingredients_text}\n"
            f"Recipe steps:\n{steps_text}\n\n"
            f"User confirmed available ingredients: {', '.join(context.confirmed_ingredients) or 'none'}\n"
            f"Missing ingredients: {', '.join(match.missing_ingredients) or 'none'}\n"
            f"Dataset-backed available substitutions: {', '.join(dataset_subs) or 'none'}\n"
            f"User dietary restrictions: {', '.join(context.user.dietary_preferences or []) or 'none'}\n"
            f"User preferred categories: {', '.join(context.user.preferred_categories or []) or 'none'}\n"
            f"Follow-up question: {context.question or 'None'}\n\n"
            "Return concise, practical cooking guidance as JSON."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _parse_json_response(raw_text: str, context: GroundedAssistantContext) -> dict[str, Any]:
        text = raw_text.strip()
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {
            "summary": text[:500] if text else f"Guidance for {context.recipe.name}",
            "step_guidance": list(context.recipe.instructions),
            "substitution_advice": [],
            "answer": text if context.question else None,
        }

    def generate_guidance(self, context: GroundedAssistantContext) -> GroundedLLMResult:
        """Run local Qwen2 inference synchronously (call via run_in_threadpool) with fallback."""
        start = time.perf_counter()
        try:
            loaded = self.load_model()
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            logger.warning("Qwen2 load error: %s", exc)
            return build_deterministic_fallback(context, reason=str(exc))

        if not loaded or self._llm is None:
            return build_deterministic_fallback(
                context,
                reason=f"Model weights not found at {self.model_path.name}",
            )

        messages = self._build_messages(context)
        try:
            with self._infer_lock:
                completion = self._llm.create_chat_completion(
                    messages=messages,
                    max_tokens=self.settings.LLM_MAX_TOKENS,
                    temperature=self.settings.LLM_TEMPERATURE,
                )
            raw_content = (
                completion.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = self._parse_json_response(raw_content, context)
            validated, warnings = validate_grounded_output(
                raw_payload=parsed,
                context=context,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return GroundedLLMResult(
                llm_available=True,
                model_name=self.model_path.name,
                summary=validated["summary"],
                step_guidance=validated["step_guidance"],
                substitution_advice=validated["substitution_advice"],
                answer=validated["answer"],
                grounding_warnings=warnings,
                generation_ms=elapsed_ms,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning("Qwen2 generation failed: %s", exc)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return build_deterministic_fallback(
                context,
                reason=str(exc),
                generation_ms=elapsed_ms,
            )
