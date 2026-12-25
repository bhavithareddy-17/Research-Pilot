"""Double-submit CSRF token generation and verification."""

import hmac
import secrets
from urllib.parse import urlparse

from fastapi import Request, status

from app.core.config import get_settings
from app.core.errors import AppError

CSRF_COOKIE_NAME = "rp_csrf"
CSRF_HEADER_NAME = "X-CSRF-Token"
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def generate_csrf_token() -> str:
    """Generate a cryptographically random URL-safe CSRF token."""
    return secrets.token_urlsafe(32)


def _origin_matches(origin: str, allowed_origins: list[str], request_host: str | None) -> bool:
    parsed = urlparse(origin)
    if not parsed.scheme or not parsed.netloc:
        return False
    normalized = f"{parsed.scheme}://{parsed.netloc}".lower()
    if normalized in {o.lower().rstrip("/") for o in allowed_origins}:
        return True
    return bool(request_host and parsed.netloc.lower() == request_host.lower())


def verify_origin_header(request: Request) -> None:
    """Reject unsafe requests carrying a foreign Origin header."""
    if request.method not in UNSAFE_METHODS:
        return
    origin = request.headers.get("origin")
    if not origin:
        return
    settings = get_settings()
    if not _origin_matches(origin, settings.cors_origins, request.headers.get("host")):
        raise AppError(
            code="invalid_origin",
            message="Cross-origin request rejected.",
            status_code=status.HTTP_403_FORBIDDEN,
        )


def verify_csrf_token(request: Request) -> None:
    """Verify Origin and double-submit CSRF cookie/header using constant-time comparison."""
    if request.method not in UNSAFE_METHODS:
        return
    verify_origin_header(request)
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
    header_token = request.headers.get(CSRF_HEADER_NAME)
    if not cookie_token or not header_token:
        raise AppError(
            code="csrf_missing",
            message="Missing CSRF token.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    if not hmac.compare_digest(cookie_token, header_token):
        raise AppError(
            code="csrf_invalid",
            message="Invalid CSRF token.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
