"""FastAPI auth, CSRF, rate-limit, and user-isolation ownership dependencies."""

import uuid
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Depends, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.cookies import ACCESS_COOKIE_NAME
from app.auth.tokens import decode_access_token
from app.core.csrf import verify_csrf_token
from app.core.errors import AppError
from app.core.rate_limit import RateLimiter
from app.db.models import Conversation, Document, User
from app.db.session import get_db_session


def get_rate_limiter(request: Request) -> RateLimiter:
    limiter: RateLimiter = request.app.state.rate_limiter
    return limiter


def get_client_ip(request: Request) -> str:
    """Return client IP (respecting single reverse proxy X-Forwarded-For only if present)."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def enforce_rate_limit(
    request: Request,
    *,
    scope: str,
    identifier: str,
    limit: int,
    window_seconds: int = 60,
) -> None:
    limiter = get_rate_limiter(request)
    result = await limiter.check(f"{scope}:{identifier}", limit, window_seconds)
    if not result.allowed:
        raise AppError(
            code="rate_limit_exceeded",
            message="Too many requests. Please try again later.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            details={"retry_after_seconds": result.retry_after_seconds},
        )


def require_csrf(request: Request) -> None:
    """Dependency enforcing Origin + double-submit CSRF verification."""
    verify_csrf_token(request)


async def get_current_user(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> User:
    """Authenticate caller from the HttpOnly access cookie and return the User row."""
    raw_token = request.cookies.get(ACCESS_COOKIE_NAME)
    if not raw_token:
        raise AppError(
            code="not_authenticated",
            message="Authentication required.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    payload = decode_access_token(raw_token)
    if payload is None:
        raise AppError(
            code="invalid_token",
            message="Authentication token is invalid or expired.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    result = await session.execute(select(User).where(User.id == payload.user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise AppError(
            code="not_authenticated",
            message="Authentication required.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    return user


def require_role(*allowed_roles: str) -> Callable[..., Coroutine[Any, Any, User]]:
    """Return a dependency restricting access to users holding one of allowed_roles."""

    async def _check(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles:
            raise AppError(
                code="forbidden",
                message="You do not have permission to perform this action.",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return user

    return _check


async def get_owned_document(
    session: AsyncSession,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
) -> Document:
    """Fetch a document strictly scoped to user_id; return 404 if missing or owned by another."""
    result = await session.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise AppError(
            code="document_not_found",
            message="Document not found.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return doc


async def get_owned_conversation(
    session: AsyncSession,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> Conversation:
    """Fetch a conversation strictly scoped to user_id; return 404 otherwise."""
    result = await session.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conv = result.scalar_one_or_none()
    if conv is None:
        raise AppError(
            code="conversation_not_found",
            message="Conversation not found.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return conv
