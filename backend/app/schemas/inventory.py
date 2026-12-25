"""Pydantic schemas for ingredient confirmation and separate pantry staples."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.scan import DetectedIngredientResponse


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    return cleaned or None


class ConfirmIngredientsRequest(BaseModel):
    """Confirm one or more detected ingredients in a scan."""

    ingredient_ids: list[int] | None = Field(
        default=None,
        description="Optional list of ingredient IDs to confirm; if omitted, confirms all.",
    )


class PantryItemCreateRequest(BaseModel):
    """Create or upsert a pantry staple separate from scanned refrigerator items."""

    name: str = Field(min_length=1, max_length=120)
    quantity: float | None = Field(default=None, gt=0.0, le=10000.0)
    unit: str | None = Field(default=None, max_length=32)
    is_available: bool = True

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("Pantry item name cannot be blank.")
        return cleaned

    @field_validator("unit")
    @classmethod
    def normalize_unit(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)


class PantryItemUpdateRequest(BaseModel):
    """Update a pantry staple's name, quantity, unit, or availability."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    quantity: float | None = Field(default=None, gt=0.0, le=10000.0)
    unit: str | None = Field(default=None, max_length=32)
    is_available: bool | None = None

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)

    @field_validator("unit")
    @classmethod
    def normalize_unit(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)


class PantryItemResponse(BaseModel):
    """Serialized pantry staple record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    name: str
    quantity: float | None = None
    unit: str | None = None
    is_available: bool
    created_at: datetime
    updated_at: datetime


class ScanInventoryResponse(BaseModel):
    """Confirmed vs pending vs rejected refrigerator inventory separated from pantry staples."""

    scan_id: int
    confirmed_fridge_ingredients: list[DetectedIngredientResponse]
    pending_fridge_ingredients: list[DetectedIngredientResponse]
    rejected_fridge_ingredients: list[DetectedIngredientResponse] = Field(default_factory=list)
    pantry_staples: list[PantryItemResponse]
    reliable_ingredient_names: list[str]
