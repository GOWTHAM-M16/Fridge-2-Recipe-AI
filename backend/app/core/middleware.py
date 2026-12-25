"""HTTP middleware for security headers and total API response-time telemetry."""

import logging
import time

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("app.telemetry")


class SecurityAndTimingMiddleware(BaseHTTPMiddleware):
    """Attach defensive HTTP headers and measure/log total API response time."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        total_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response.headers["X-Response-Time-Ms"] = f"{total_ms:.2f}"
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        path = request.url.path
        if "/auth/" in path or "/users/" in path:
            response.headers.setdefault("Cache-Control", "no-store")

        logger.info(
            "HTTP %s %s status=%d total_response_ms=%.2f",
            request.method,
            path,
            response.status_code,
            total_ms,
        )
        return response
