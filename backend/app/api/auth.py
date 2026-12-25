"""Authentication API routes (/api/v1/auth/*)."""

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.cookies import REFRESH_COOKIE_NAME, clear_auth_cookies, set_auth_cookies
from app.auth.dependencies import (
    enforce_rate_limit,
    get_client_ip,
    get_current_user,
    require_csrf,
)
from app.auth.service import (
    authenticate_user,
    issue_session_tokens,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)
from app.core.config import get_settings
from app.core.csrf import verify_origin_header
from app.core.errors import AppError
from app.db.models import User
from app.db.session import get_db_session
from app.schemas.auth import (
    AuthResponse,
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _to_user_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
    )


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db_session),
) -> AuthResponse:
    """Register a new account with an invite code and start a session."""
    settings = get_settings()
    verify_origin_header(request)
    await enforce_rate_limit(
        request,
        scope="register",
        identifier=get_client_ip(request),
        limit=settings.register_rate_limit_per_minute,
        window_seconds=60,
    )
    user = await register_user(
        session,
        email=str(payload.email),
        password=payload.password,
        invite_code=payload.invite_code,
    )
    access_token, refresh_token = await issue_session_tokens(session, user)
    csrf_token = set_auth_cookies(response, access_token, refresh_token)
    return AuthResponse(user=_to_user_response(user), csrf_token=csrf_token)


@router.post("/login", response_model=AuthResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db_session),
) -> AuthResponse:
    """Sign in with email and password, setting HttpOnly session cookies."""
    settings = get_settings()
    verify_origin_header(request)
    ip = get_client_ip(request)
    await enforce_rate_limit(
        request,
        scope="login",
        identifier=ip,
        limit=settings.login_rate_limit_per_minute,
        window_seconds=60,
    )
    user = await authenticate_user(session, email=str(payload.email), password=payload.password)
    access_token, refresh_token = await issue_session_tokens(session, user)
    csrf_token = set_auth_cookies(response, access_token, refresh_token)
    return AuthResponse(user=_to_user_response(user), csrf_token=csrf_token)


@router.post("/refresh", response_model=AuthResponse, dependencies=[Depends(require_csrf)])
async def refresh(
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db_session),
) -> AuthResponse:
    """Rotate refresh token and issue a fresh short-lived access token."""
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    if not raw_refresh:
        clear_auth_cookies(response)
        raise AppError(
            code="invalid_refresh_token",
            message="Session expired or invalid. Please sign in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    try:
        user, access_token, new_refresh = await rotate_refresh_token(session, raw_refresh)
    except AppError:
        clear_auth_cookies(response)
        raise
    csrf_token = set_auth_cookies(response, access_token, new_refresh)
    return AuthResponse(user=_to_user_response(user), csrf_token=csrf_token)


@router.post("/logout", response_model=MessageResponse, dependencies=[Depends(require_csrf)])
async def logout(
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db_session),
) -> MessageResponse:
    """Revoke the current refresh token family and clear cookies."""
    await revoke_refresh_token(session, request.cookies.get(REFRESH_COOKIE_NAME))
    clear_auth_cookies(response)
    return MessageResponse(status="logged_out")


@router.get("/me", response_model=UserResponse)
async def me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the currently authenticated user."""
    return _to_user_response(current_user)
