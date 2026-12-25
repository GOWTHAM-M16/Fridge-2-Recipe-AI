"""Protected routes for user profile, password updates, and user-scoped history."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, rate_limit_api
from app.models.user import User
from app.schemas.auth import MessageResponse, PasswordChangeRequest
from app.schemas.user import (
    DashboardSummaryResponse,
    PaginatedHistoryResponse,
    RatingHistoryItemResponse,
    ScanHistoryItemResponse,
    UserProfileResponse,
    UserProfileUpdateRequest,
)
from app.services.user_service import UserService

router = APIRouter(
    prefix="/users",
    tags=["Users"],
    dependencies=[Depends(rate_limit_api)],
)


@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get authenticated user's profile",
)
def get_my_profile(
    current_user: Annotated[User, Depends(get_current_user)],
) -> UserProfileResponse:
    """Return the authenticated user's profile without sensitive fields."""
    return UserProfileResponse.model_validate(current_user)


@router.patch(
    "/me",
    response_model=UserProfileResponse,
    summary="Update authenticated user's profile and preferences",
)
def update_my_profile(
    payload: UserProfileUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> UserProfileResponse:
    """Update saved profile info, dietary tags, categories, or prep-time preference."""
    updated = UserService(db).update_profile(current_user, payload)
    return UserProfileResponse.model_validate(updated)


@router.post(
    "/me/password",
    response_model=MessageResponse,
    summary="Change authenticated user's password",
)
def change_my_password(
    payload: PasswordChangeRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Verify current password and store a new Argon2id password hash."""
    UserService(db).change_password(current_user, payload)
    return MessageResponse(detail="Password updated successfully.")


@router.get(
    "/me/dashboard",
    response_model=DashboardSummaryResponse,
    summary="Get authenticated user's live dashboard statistics",
)
def get_my_dashboard(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DashboardSummaryResponse:
    """Return real per-user counts and latest scans for the dashboard."""
    return UserService(db).get_dashboard_summary(current_user)


@router.get(
    "/me/scans",
    response_model=PaginatedHistoryResponse[ScanHistoryItemResponse],
    summary="List authenticated user's refrigerator scan history",
)
def list_my_scans(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> PaginatedHistoryResponse[ScanHistoryItemResponse]:
    """Return paginated scan history belonging solely to the authenticated user."""
    return UserService(db).list_scans(current_user, offset=offset, limit=limit)


@router.get(
    "/me/scans/{scan_id}",
    response_model=ScanHistoryItemResponse,
    summary="Get a single refrigerator scan owned by the user",
)
def get_my_scan(
    scan_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ScanHistoryItemResponse:
    """Return a single scan only if it belongs to the authenticated user."""
    scan = UserService(db).get_owned_scan(current_user, scan_id)
    return ScanHistoryItemResponse.model_validate(scan)


@router.get(
    "/me/ratings",
    response_model=PaginatedHistoryResponse[RatingHistoryItemResponse],
    summary="List authenticated user's recipe ratings",
)
def list_my_ratings(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> PaginatedHistoryResponse[RatingHistoryItemResponse]:
    """Return paginated recipe ratings belonging solely to the authenticated user."""
    return UserService(db).list_ratings(current_user, offset=offset, limit=limit)
