"""Export all SQLAlchemy ORM models so metadata registration is automatic."""

from app.models.auth import RevokedToken
from app.models.feedback import DetectionFeedback
from app.models.interaction import RecipeRating, UserRecipeActivity
from app.models.recipe import Recipe
from app.models.scan import DetectedIngredient, FridgeScan, PantryItem
from app.models.user import User

__all__ = [
    "DetectedIngredient",
    "DetectionFeedback",
    "FridgeScan",
    "PantryItem",
    "Recipe",
    "RecipeRating",
    "RevokedToken",
    "User",
    "UserRecipeActivity",
]
