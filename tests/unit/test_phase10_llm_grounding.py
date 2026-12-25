"""Phase 10 unit tests: Qwen2 grounding validation and unavailable-model fallback."""

from pathlib import Path

from app.ai.llm_service import (
    GroundedAssistantContext,
    QwenCookingAssistant,
    validate_grounded_output,
)
from app.core.config import Settings
from app.models.recipe import Recipe
from app.models.user import User
from app.services.matching_service import RecipeMatchingEngine


def _sample_context() -> GroundedAssistantContext:
    recipe = Recipe(
        id="llm_unit_1",
        name="Spinach Omelette",
        description="Quick omelette",
        category="Breakfast",
        cuisine="International",
        ingredients=[
            {"name": "egg", "quantity": 3, "unit": "pcs", "optional": False, "substitutions": []},
            {"name": "spinach", "quantity": 1, "unit": "cup", "optional": False, "substitutions": []},
        ],
        prep_time_minutes=4,
        cook_time_minutes=6,
        difficulty="easy",
        instructions=["Beat eggs", "Cook with spinach"],
        nutrition=None,
        dietary_tags=["vegetarian", "gluten-free"],
    )
    match = RecipeMatchingEngine.evaluate_recipe(
        recipe,
        available_ingredients={"egg"},
    ).match
    user = User(
        id=1,
        email="u@example.com",
        username="u",
        hashed_password="pw",
        dietary_preferences=["vegetarian"],
        preferred_categories=["Breakfast"],
    )
    return GroundedAssistantContext(
        recipe=recipe,
        match_info=match,
        confirmed_ingredients=["egg"],
        user=user,
        mode="explain",
        question="Can I make this right now?",
    )


def test_grounding_validator_blocks_invented_availability_and_nutrition() -> None:
    """Verify grounding validator catches hallucinated availability and fake nutrition numbers."""
    ctx = _sample_context()
    hallucinated_payload = {
        "summary": "Great news! You already have spinach in your fridge. This dish has 340 calories and 24g protein.",
        "step_guidance": ["Beat eggs and cook."],
        "substitution_advice": [],
        "answer": "You have spinach ready to go with 250 kcal per serving.",
    }
    cleaned, warnings = validate_grounded_output(raw_payload=hallucinated_payload, context=ctx)
    assert len(warnings) >= 2
    assert "340 calories" not in cleaned["summary"]
    assert "250 kcal" not in (cleaned["answer"] or "")
    assert "missing from confirmed inventory" in cleaned["summary"]


def test_missing_gguf_model_degrades_gracefully_without_crashing(tmp_path: Path) -> None:
    """Verify QwenCookingAssistant falls back honestly when GGUF file is missing."""
    ctx = _sample_context()
    assistant = QwenCookingAssistant(
        Settings(LLM_MODEL_PATH=tmp_path / "missing_qwen2.gguf")
    )
    result = assistant.generate_guidance(ctx)
    assert result.llm_available is False
    assert "spinach" in result.summary.lower()
    assert result.step_guidance == ["Beat eggs", "Cook with spinach"]
