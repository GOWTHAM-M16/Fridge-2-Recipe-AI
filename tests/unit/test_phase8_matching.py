"""Phase 8 unit tests: Starter dataset integrity and deterministic recipe matching."""

import json

from app.core.config import PROJECT_ROOT
from app.models.recipe import Recipe
from app.services.matching_service import RecipeMatchingEngine, normalize_ingredient_name


def test_starter_dataset_has_over_100_diverse_recipes_without_fake_nutrition() -> None:
    """Verify starter dataset has >= 100 Indian and international recipes and no fake nutrition."""
    dataset_path = PROJECT_ROOT / "data" / "recipes" / "recipes_starter.json"
    recipes = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert len(recipes) >= 100
    ids = [r["id"] for r in recipes]
    assert len(ids) == len(set(ids))

    cuisines = {r["cuisine"] for r in recipes}
    assert "Indian" in cuisines
    assert len([r for r in recipes if r["cuisine"] == "Indian"]) >= 40
    assert len([r for r in recipes if r["cuisine"] != "Indian"]) >= 50

    for r in recipes:
        assert r["ingredients"], f"Recipe {r['id']} has empty ingredients"
        assert r["instructions"], f"Recipe {r['id']} has empty instructions"
        assert r["nutrition"] is None, f"Recipe {r['id']} should not fabricate nutrition"


def test_ingredient_matching_classifications_and_substitutions() -> None:
    """Verify CAN_MAKE_NOW, ALTERNATIVE_RECIPE, ALMOST_READY, and missing ingredient rules."""
    recipe = Recipe(
        id="unit_paneer",
        name="Paneer Scramble",
        description="Quick paneer dish",
        category="Breakfast",
        cuisine="Indian",
        ingredients=[
            {"name": "paneer", "quantity": 200, "unit": "g", "optional": False, "substitutions": ["tofu"]},
            {"name": "tomato", "quantity": 1, "unit": "medium", "optional": False, "substitutions": []},
            {"name": "cilantro", "quantity": 1, "unit": "tbsp", "optional": True, "substitutions": []},
        ],
        prep_time_minutes=5,
        cook_time_minutes=8,
        difficulty="easy",
        instructions=["Cook tomato", "Add paneer"],
        nutrition=None,
        dietary_tags=["vegetarian", "gluten-free"],
    )

    # 1. All required present -> CAN_MAKE_NOW (even without optional cilantro)
    res_full = RecipeMatchingEngine.evaluate_recipe(
        recipe,
        available_ingredients={"paneer", normalize_ingredient_name("tomatoes")},
    )
    assert res_full.match.match_status == "CAN_MAKE_NOW"
    assert res_full.match.is_fully_cookable is True
    assert res_full.match.missing_ingredients == []
    assert res_full.match.coverage_percent == 100.0

    # 2. Supported dataset substitution available -> ALTERNATIVE_RECIPE
    res_alt = RecipeMatchingEngine.evaluate_recipe(
        recipe,
        available_ingredients={"tofu", "tomato"},
    )
    assert res_alt.match.match_status == "ALTERNATIVE_RECIPE"
    assert res_alt.match.is_fully_cookable is False
    assert res_alt.match.missing_ingredients == []
    assert len(res_alt.match.substitutions_available) == 1
    assert res_alt.match.substitutions_available[0].substitute_with == "tofu"

    # 3. Missing required ingredient -> ALMOST_READY and never fully cookable
    res_missing = RecipeMatchingEngine.evaluate_recipe(
        recipe,
        available_ingredients={"paneer"},
    )
    assert res_missing.match.match_status == "ALMOST_READY"
    assert res_missing.match.is_fully_cookable is False
    assert res_missing.match.missing_ingredients == ["tomato"]


def test_common_fridge_scan_combos_have_can_make_now_recipes() -> None:
    """Verify fridge detections (apple/orange/broccoli/carrot) yield direct CAN_MAKE_NOW recipes."""
    dataset_path = PROJECT_ROOT / "data" / "recipes" / "recipes_starter.json"
    raw_recipes = json.loads(dataset_path.read_text(encoding="utf-8"))
    models = [
        Recipe(
            id=r["id"],
            name=r["name"],
            description=r["description"],
            category=r["category"],
            cuisine=r["cuisine"],
            ingredients=r["ingredients"],
            prep_time_minutes=r["prep_time_minutes"],
            cook_time_minutes=r["cook_time_minutes"],
            difficulty=r["difficulty"],
            instructions=r["instructions"],
            nutrition=r["nutrition"],
            dietary_tags=r.get("dietary_tags", []),
        )
        for r in raw_recipes
    ]

    for combo in ({"apple", "orange"}, {"broccoli", "carrot"}, {"orange", "broccoli"}, {"apple"}):
        can_make = [
            m
            for m in models
            if RecipeMatchingEngine.evaluate_recipe(
                m, available_ingredients=combo
            ).match.match_status
            == "CAN_MAKE_NOW"
        ]
        assert can_make, f"Expected at least one CAN_MAKE_NOW recipe for scanned set {combo}"


def test_expanded_produce_and_packaged_food_synonyms() -> None:
    """Verify multi-product produce, greens, dairy, and packaged labels normalize cleanly."""
    assert normalize_ingredient_name("red bell pepper") == "bell pepper"
    assert normalize_ingredient_name("yellow bell pepper") == "bell pepper"
    assert normalize_ingredient_name("red onion") == "onion"
    assert normalize_ingredient_name("aubergine") == "eggplant"
    assert normalize_ingredient_name("brinjal") == "eggplant"
    assert normalize_ingredient_name("beets") == "beetroot"
    assert normalize_ingredient_name("milk carton") == "milk"
    assert normalize_ingredient_name("yogurt cup") == "yogurt"
    assert normalize_ingredient_name("cheese block") == "cheese"
    assert normalize_ingredient_name("green leaves") == "spinach"
    assert normalize_ingredient_name("scallions") == "green onion"
