"""Thread-safe sliding-window in-memory rate limiter for API and auth protection."""

import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request, status
from fastapi.responses import JSONResponse


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window request rate limiter."""

    def __init__(self, *, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str, limit: int) -> tuple[bool, int]:
        """Record a hit for `key` and return `(allowed, retry_after_seconds)`."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            if len(self._buckets) > 512:
                stale_keys = [
                    k
                    for k, entries in self._buckets.items()
                    if not entries or entries[-1] <= cutoff
                ]
                for stale_key in stale_keys:
                    del self._buckets[stale_key]

            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets."""
        with self._lock:
            self._buckets.clear()


def extract_client_ip(request: Request) -> str:
    """Extract client IP address safely without trusting spoofable headers blindly."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_exceeded_response(retry_after: int) -> JSONResponse:
    """Build standardized HTTP 429 response."""
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(retry_after)},
        content={
            "error": {
                "code": "rate_limit_exceeded",
                "message": "Too many requests. Please wait and try again.",
                "details": {"retry_after_seconds": retry_after},
            }
        },
    )
