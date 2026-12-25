"""Auth cookie management (HttpOnly, Secure, SameSite=Lax + double-submit CSRF cookie)."""

from fastapi import Response

from app.core.config import get_settings
from app.core.csrf import CSRF_COOKIE_NAME, generate_csrf_token

ACCESS_COOKIE_NAME = "rp_access"
REFRESH_COOKIE_NAME = "rp_refresh"
REFRESH_COOKIE_PATH = "/api/v1/auth"


def set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> str:
    """Attach access, refresh, and readable CSRF cookies to the response."""
    settings = get_settings()
    domain = settings.cookie_domain or None
    csrf_token = generate_csrf_token()

    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        max_age=settings.access_token_expire_minutes * 60,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
        domain=domain,
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        max_age=settings.refresh_token_expire_days * 24 * 3600,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path=REFRESH_COOKIE_PATH,
        domain=domain,
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=settings.refresh_token_expire_days * 24 * 3600,
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
        domain=domain,
    )
    return csrf_token


def clear_auth_cookies(response: Response) -> None:
    """Clear access, refresh, and CSRF cookies."""
    settings = get_settings()
    domain = settings.cookie_domain or None
    response.delete_cookie(key=ACCESS_COOKIE_NAME, path="/", domain=domain)
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path=REFRESH_COOKIE_PATH, domain=domain)
    response.delete_cookie(key=CSRF_COOKIE_NAME, path="/", domain=domain)
