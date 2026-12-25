"""Deterministic ingredient normalization and recipe matching engine."""

from dataclasses import dataclass

from app.models.recipe import Recipe
from app.schemas.recipe import (
    RecipeMatchResponse,
    RecipeSummaryResponse,
    SubstitutionMatchResponse,
)

# Documented synonym normalization table (never guesses quantities or unrelated foods).
INGREDIENT_SYNONYMS: dict[str, str] = {
    "tomatoes": "tomato",
    "onions": "onion",
    "potatoes": "potato",
    "carrots": "carrot",
    "eggs": "egg",
    "apples": "apple",
    "bananas": "banana",
    "oranges": "orange",
    "mushrooms": "mushroom",
    "cucumbers": "cucumber",
    "cabbages": "cabbage",
    "lemons": "lemon",
    "limes": "lime",
    "chickpeas": "chickpeas",
    "garbanzo beans": "chickpeas",
    "garbanzo": "chickpeas",
    "bell peppers": "bell pepper",
    "capsicum": "bell pepper",
    "red bell pepper": "bell pepper",
    "yellow bell pepper": "bell pepper",
    "green bell pepper": "bell pepper",
    "orange bell pepper": "bell pepper",
    "red onion": "onion",
    "white onion": "onion",
    "yellow onion": "onion",
    "sweet onion": "onion",
    "scallion": "green onion",
    "scallions": "green onion",
    "spring onion": "green onion",
    "green onions": "green onion",
    "aubergine": "eggplant",
    "brinjal": "eggplant",
    "eggplants": "eggplant",
    "beet": "beetroot",
    "beets": "beetroot",
    "baby spinach": "spinach",
    "green leaves": "spinach",
    "romaine lettuce": "lettuce",
    "iceberg lettuce": "lettuce",
    "red leaf lettuce": "lettuce",
    "red cabbage": "cabbage",
    "green cabbage": "cabbage",
    "cherry tomato": "tomato",
    "cherry tomatoes": "tomato",
    "green chilies": "green chili",
    "green chilly": "green chili",
    "chili pepper": "green chili",
    "chilies": "green chili",
    "chili": "green chili",
    "cilantro": "cilantro",
    "coriander leaves": "cilantro",
    "fresh coriander": "cilantro",
    "peas": "green peas",
    "strawberries": "strawberry",
    "yogurt": "yogurt",
    "yogurt cup": "yogurt",
    "curd": "yogurt",
    "plain yogurt": "yogurt",
    "greek yogurt": "yogurt",
    "milk carton": "milk",
    "milk bottle": "milk",
    "milk jug": "milk",
    "raw chicken": "chicken",
    "chicken meat": "chicken",
    "poultry": "chicken",
    "raw meat": "meat",
    "prawns": "shrimp",
    "prawn": "shrimp",
    "coriander": "cilantro",
    "parsley leaves": "parsley",
    "cantaloupe": "melon",
    "cantaloup": "melon",
    "green chili pepper": "green chili",
    "red chili": "green chili",
    "red chili pepper": "green chili",
    "cheddar": "cheese",
    "mozzarella": "cheese",
    "cheese block": "cheese",
    "butter stick": "butter",
    "olive oil": "olive oil",
    "cooking oil": "oil",
    "vegetable oil": "oil",
    "bread slices": "bread",
    "rolled oats": "oats",
}


def normalize_ingredient_name(raw_name: str) -> str:
    """Normalize an ingredient name to canonical lowercase form."""
    cleaned = " ".join(raw_name.strip().lower().split())
    if not cleaned:
        return ""
    if cleaned in INGREDIENT_SYNONYMS:
        return INGREDIENT_SYNONYMS[cleaned]
    if cleaned.endswith("es") and len(cleaned) > 4 and cleaned[:-2] in INGREDIENT_SYNONYMS.values():
        return cleaned[:-2]
    if cleaned.endswith("s") and len(cleaned) > 3 and cleaned[:-1] in INGREDIENT_SYNONYMS.values():
        return cleaned[:-1]
    return cleaned


@dataclass(slots=True)
class EvaluatedRecipeMatch:
    """Internal match output shared by RecipeService and RecommendationService."""

    match: RecipeMatchResponse
    coverage_ratio: float


def build_recipe_summary(
    recipe: Recipe,
    *,
    rating_agg: tuple[float, int] | None = None,
) -> RecipeSummaryResponse:
    """Convert Recipe ORM model into public RecipeSummaryResponse with honest nutrition status."""
    avg_rating = rating_agg[0] if rating_agg else None
    rating_count = rating_agg[1] if rating_agg else 0
    return RecipeSummaryResponse(
        id=recipe.id,
        name=recipe.name,
        description=recipe.description,
        image_url=recipe.image_url,
        category=recipe.category,
        cuisine=recipe.cuisine,
        prep_time_minutes=recipe.prep_time_minutes,
        cook_time_minutes=recipe.cook_time_minutes,
        total_time_minutes=recipe.prep_time_minutes + recipe.cook_time_minutes,
        difficulty=recipe.difficulty,
        dietary_tags=list(recipe.dietary_tags or []),
        nutrition_status="available" if recipe.nutrition is not None else "unavailable",
        nutrition=recipe.nutrition,
        average_rating=avg_rating,
        rating_count=rating_count,
    )


class RecipeMatchingEngine:
    """Evaluates ingredient coverage, missing items, and dataset-backed substitutions."""

    @staticmethod
    def evaluate_recipe(
        recipe: Recipe,
        *,
        available_ingredients: set[str],
        rating_agg: tuple[float, int] | None = None,
    ) -> EvaluatedRecipeMatch:
        """Compare required recipe ingredients strictly against confirmed available items."""
        matched: list[str] = []
        missing: list[str] = []
        substitutions: list[SubstitutionMatchResponse] = []

        required_items = [
            item for item in (recipe.ingredients or []) if not item.get("optional", False)
        ]

        for item in required_items:
            raw_name = str(item.get("name", ""))
            canonical = normalize_ingredient_name(raw_name)
            if not canonical:
                continue

            if canonical in available_ingredients:
                matched.append(raw_name)
                continue

            # Only check substitutions explicitly present in recipe data.
            sub_match: str | None = None
            for candidate in item.get("substitutions") or []:
                norm_sub = normalize_ingredient_name(str(candidate))
                if norm_sub in available_ingredients:
                    sub_match = str(candidate)
                    break

            if sub_match is not None:
                substitutions.append(
                    SubstitutionMatchResponse(
                        missing_ingredient=raw_name,
                        substitute_with=sub_match,
                    )
                )
            else:
                missing.append(raw_name)

        total_required = len(matched) + len(substitutions) + len(missing)
        if total_required == 0:
            coverage_ratio = 0.0
        else:
            # Direct matches count 1.0; validated dataset substitutions count 0.85 toward readiness.
            coverage_ratio = (len(matched) + 0.85 * len(substitutions)) / float(total_required)
        coverage_percent = round(coverage_ratio * 100.0, 1)

        if not missing and not substitutions:
            match_status = "CAN_MAKE_NOW"
            is_fully_cookable = True
            reason = f"All {len(matched)} required ingredients confirmed available."
        elif not missing and substitutions:
            match_status = "ALTERNATIVE_RECIPE"
            is_fully_cookable = False
            sub_desc = ", ".join(
                f"{s.substitute_with} for {s.missing_ingredient}" for s in substitutions
            )
            reason = f"Ready with documented substitution(s): {sub_desc}."
        else:
            match_status = "ALMOST_READY"
            is_fully_cookable = False
            if matched:
                reason = (
                    f"{len(matched)}/{total_required} required ingredients available; "
                    f"missing {len(missing)} item(s)."
                )
            else:
                reason = f"Missing {len(missing)} required ingredient(s)."

        summary = build_recipe_summary(recipe, rating_agg=rating_agg)
        match_resp = RecipeMatchResponse(
            recipe=summary,
            match_status=match_status,
            coverage_percent=coverage_percent,
            matched_ingredients=matched,
            missing_ingredients=missing,
            substitutions_available=substitutions,
            is_fully_cookable=is_fully_cookable,
            recommendation_reason=reason,
        )
        return EvaluatedRecipeMatch(match=match_resp, coverage_ratio=coverage_ratio)
