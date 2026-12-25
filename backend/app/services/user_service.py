"""User profile, preference, and per-user resource authorization service."""

from sqlalchemy.orm import Session

from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.core.security import hash_password, verify_password
from app.models.scan import FridgeScan
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.schemas.auth import PasswordChangeRequest
from app.schemas.user import (
    DashboardStatsResponse,
    DashboardSummaryResponse,
    PaginatedHistoryResponse,
    RatingHistoryItemResponse,
    ScanHistoryItemResponse,
    UserProfileUpdateRequest,
)


class UserService:
    """Service managing user profiles, password updates, and private user history."""

    def __init__(self, session: Session) -> None:
        self.users = UserRepository(session)

    @staticmethod
    def assert_ownership(
        *,
        owner_user_id: int,
        current_user_id: int,
        resource_name: str = "resource",
    ) -> None:
        """Ensure users can only access or mutate their own private resources."""
        if owner_user_id != current_user_id:
            raise ForbiddenError(f"You do not have permission to access this {resource_name}.")

    def update_profile(self, user: User, payload: UserProfileUpdateRequest) -> User:
        """Update allowed profile attributes and saved dietary/category preferences."""
        fields_set = payload.model_fields_set
        if "full_name" in fields_set:
            user.full_name = payload.full_name
        if "dietary_preferences" in fields_set and payload.dietary_preferences is not None:
            user.dietary_preferences = payload.dietary_preferences
        if "preferred_categories" in fields_set and payload.preferred_categories is not None:
            user.preferred_categories = payload.preferred_categories
        if "preferred_prep_time_minutes" in fields_set:
            user.preferred_prep_time_minutes = payload.preferred_prep_time_minutes
        return self.users.save_user(user)

    def change_password(self, user: User, payload: PasswordChangeRequest) -> None:
        """Verify current password and persist a new Argon2id hash."""
        if not verify_password(payload.current_password, user.hashed_password):
            raise UnauthorizedError("Current password is incorrect.")
        user.hashed_password = hash_password(payload.new_password)
        self.users.save_user(user)

    def list_scans(
        self,
        user: User,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> PaginatedHistoryResponse[ScanHistoryItemResponse]:
        """Return paginated refrigerator scans belonging strictly to `user`."""
        scans, total = self.users.list_user_scans(user.id, offset=offset, limit=limit)
        return PaginatedHistoryResponse[ScanHistoryItemResponse](
            items=[ScanHistoryItemResponse.model_validate(item) for item in scans],
            total=total,
            offset=offset,
            limit=limit,
        )

    def get_owned_scan(self, user: User, scan_id: int) -> FridgeScan:
        """Fetch a scan and enforce strict per-user ownership."""
        scan = self.users.get_scan_by_id(scan_id)
        if scan is None:
            raise NotFoundError("Scan not found.")
        self.assert_ownership(
            owner_user_id=scan.user_id,
            current_user_id=user.id,
            resource_name="scan",
        )
        return scan

    def list_ratings(
        self,
        user: User,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> PaginatedHistoryResponse[RatingHistoryItemResponse]:
        """Return paginated recipe ratings belonging strictly to `user`."""
        ratings, total = self.users.list_user_ratings(user.id, offset=offset, limit=limit)
        return PaginatedHistoryResponse[RatingHistoryItemResponse](
            items=[RatingHistoryItemResponse.model_validate(item) for item in ratings],
            total=total,
            offset=offset,
            limit=limit,
        )

    def get_dashboard_summary(self, user: User) -> DashboardSummaryResponse:
        """Compute live dashboard statistics and latest scans for `user`."""
        counts = self.users.get_dashboard_counts(user.id)
        recent_scans, _ = self.users.list_user_scans(user.id, offset=0, limit=5)
        return DashboardSummaryResponse(
            stats=DashboardStatsResponse(**counts),
            recent_scans=[ScanHistoryItemResponse.model_validate(scan) for scan in recent_scans],
        )
