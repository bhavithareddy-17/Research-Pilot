"""HTTP middleware for request_id correlation and structured request logs."""

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = structlog.get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a unique request_id to every request, response, and log event."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        incoming_id = request.headers.get(REQUEST_ID_HEADER)
        request_id = (
            incoming_id if incoming_id and len(incoming_id) <= 128 else str(uuid.uuid4())
        )

        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            # Never log query strings, headers, cookies, or request/response bodies.
            if request.url.path not in ("/api/v1/health", "/health"):
                logger.info(
                    "http_request",
                    method=request.method,
                    path=request.url.path,
                    duration_ms=elapsed_ms,
                )

        response.headers[REQUEST_ID_HEADER] = request_id
        return response
