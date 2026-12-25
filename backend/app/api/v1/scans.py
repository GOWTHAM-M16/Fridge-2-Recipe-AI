"""HTTP routes for refrigerator image scanning and YOLOv8 detection retrieval."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user, get_db, rate_limit_api
from app.core.config import Settings
from app.core.exceptions import DomainValidationError
from app.models.user import User
from app.schemas.auth import MessageResponse
from app.schemas.inventory import ConfirmIngredientsRequest, ScanInventoryResponse
from app.schemas.scan import (
    CropDetectRequest,
    CropDetectResponse,
    DetectedIngredientResponse,
    IngredientCreateRequest,
    IngredientUpdateRequest,
    ScanDetailResponse,
    VerifyUncertainResponse,
)
from app.services.inventory_service import InventoryService
from app.services.scan_service import ScanService

router = APIRouter(
    prefix="/scans",
    tags=["Scans"],
    dependencies=[Depends(rate_limit_api)],
)


def _get_scan_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> ScanService:
    return ScanService(db, settings, request.app.state.ai_registry)


@router.post(
    "",
    response_model=ScanDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload or capture a refrigerator image and run YOLOv8 detection",
)
async def create_fridge_scan(
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> ScanDetailResponse:
    """Validate uploaded JPEG/PNG/WebP image, preprocess with OpenCV, and detect items."""
    # Read bounded by max_upload_size_bytes + 1 to prevent unbounded memory consumption.
    max_bytes = settings.max_upload_size_bytes
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise DomainValidationError(
            f"Image exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )
    return await service.process_upload(user=current_user, raw_bytes=raw_bytes)


@router.get(
    "/{scan_id}",
    response_model=ScanDetailResponse,
    summary="Get scan metadata and detected ingredients",
)
def get_scan(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> ScanDetailResponse:
    """Fetch a single scan owned by the authenticated user."""
    return service.get_owned_scan_detail(user=current_user, scan_id=scan_id)


@router.get(
    "/{scan_id}/image",
    summary="Fetch preprocessed refrigerator image owned by the authenticated user",
)
def get_scan_image(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> FileResponse:
    """Serve the user's own uploaded refrigerator image securely."""
    image_path, media_type = service.get_owned_scan_image_path(
        user=current_user,
        scan_id=scan_id,
    )
    return FileResponse(path=image_path, media_type=media_type)


@router.post(
    "/{scan_id}/crop-detect",
    response_model=CropDetectResponse,
    summary="Crop a bounding box via OpenCV and run YOLOv8 recognition on the region",
)
async def detect_crop_region(
    scan_id: int,
    payload: CropDetectRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> CropDetectResponse:
    """Crop the selected region in original coordinates and detect the ingredient."""
    return await service.detect_crop_region(
        user=current_user,
        scan_id=scan_id,
        payload=payload,
    )


@router.post(
    "/{scan_id}/ingredients",
    response_model=DetectedIngredientResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a manual or drawn bounding box ingredient to a scan",
)
def add_scan_ingredient(
    scan_id: int,
    payload: IngredientCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> DetectedIngredientResponse:
    """Add a manually labeled or newly drawn ingredient rectangle."""
    return service.add_scan_ingredient(
        user=current_user,
        scan_id=scan_id,
        payload=payload,
    )


@router.patch(
    "/{scan_id}/ingredients/{ingredient_id}",
    response_model=DetectedIngredientResponse,
    summary="Update ingredient name, bounding box coordinates, confirmation, or quantity",
)
def update_scan_ingredient(
    scan_id: int,
    ingredient_id: int,
    payload: IngredientUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> DetectedIngredientResponse:
    """Persist moved/resized bounding boxes, corrected labels, or user confirmations."""
    return service.update_scan_ingredient(
        user=current_user,
        scan_id=scan_id,
        ingredient_id=ingredient_id,
        payload=payload,
    )


@router.delete(
    "/{scan_id}/ingredients/{ingredient_id}",
    response_model=MessageResponse,
    summary="Delete a false detection or bounding box from a scan",
)
def delete_scan_ingredient(
    scan_id: int,
    ingredient_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> MessageResponse:
    """Remove an ingredient detection from the user's scan."""
    service.delete_scan_ingredient(
        user=current_user,
        scan_id=scan_id,
        ingredient_id=ingredient_id,
    )
    return MessageResponse(detail="Ingredient removed from scan.")


@router.get(
    "/{scan_id}/inventory",
    response_model=ScanInventoryResponse,
    summary="Get confirmed vs pending fridge ingredients and separate pantry staples",
)
def get_scan_inventory(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    include_pantry: bool = True,
) -> ScanInventoryResponse:
    """Return reliable confirmed fridge items separated from pantry staples."""
    return InventoryService(db).get_scan_inventory(
        user=current_user,
        scan_id=scan_id,
        include_pantry=include_pantry,
    )


@router.post(
    "/{scan_id}/confirm",
    response_model=ScanInventoryResponse,
    summary="Confirm detected ingredients in a scan",
)
def confirm_scan_ingredients(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    payload: ConfirmIngredientsRequest | None = None,
) -> ScanInventoryResponse:
    """Mark selected (or all) detected items in the scan as confirmed."""
    return InventoryService(db).confirm_scan_ingredients(
        user=current_user,
        scan_id=scan_id,
        ingredient_ids=payload.ingredient_ids if payload else None,
    )


@router.post(
    "/{scan_id}/rescan",
    response_model=ScanDetailResponse,
    summary="Re-run local YOLO detection on an uploaded refrigerator image",
)
async def rescan_fridge_image(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> ScanDetailResponse:
    """Re-run local ingredient detection while keeping confirmed and rejected items intact."""
    return await service.rescan_image(user=current_user, scan_id=scan_id)


@router.post(
    "/{scan_id}/verify-uncertain",
    response_model=VerifyUncertainResponse,
    summary="Verify uncertain boxes and discover missed items via Gemini Vision",
)
async def verify_uncertain_scan_ingredients(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    service: Annotated[ScanService, Depends(_get_scan_service)],
) -> VerifyUncertainResponse:
    """Use secondary Gemini Vision analysis to verify uncertain boxes and find missed items."""
    return await service.verify_uncertain_ingredients(user=current_user, scan_id=scan_id)
