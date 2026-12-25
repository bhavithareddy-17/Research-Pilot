"""Authentication domain logic: invite codes, registration, login, refresh rotation."""

import secrets
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import status
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password, needs_rehash, verify_password
from app.auth.tokens import create_access_token, generate_opaque_token, hash_token
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.models import InviteCode, RefreshToken, User


def _as_utc(dt: datetime) -> datetime:
    """Normalize naive SQLite datetimes to UTC for safe comparisons."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def normalize_email(email: str) -> str:
    return email.strip().lower()


async def create_invite_code(
    session: AsyncSession,
    *,
    label: str = "",
    max_uses: int = 1,
    expires_in_days: int | None = 30,
) -> tuple[str, InviteCode]:
    """Mint a new invite code, persist only its SHA-256 hash, and return plaintext once."""
    if max_uses < 1:
        raise ValueError("max_uses must be >= 1")
    raw_code = f"rp_{secrets.token_urlsafe(18)}"
    expires_at = (
        datetime.now(UTC) + timedelta(days=expires_in_days)
        if expires_in_days is not None
        else None
    )
    invite = InviteCode(
        code_hash=hash_token(raw_code),
        label=label,
        max_uses=max_uses,
        used_count=0,
        expires_at=expires_at,
    )
    session.add(invite)
    await session.commit()
    await session.refresh(invite)
    return raw_code, invite


async def _consume_invite_code(session: AsyncSession, raw_code: str) -> None:
    """Atomically validate and consume one use of an invite code."""
    code_hash = hash_token(raw_code.strip())
    stmt = select(InviteCode).where(InviteCode.code_hash == code_hash)
    result = await session.execute(stmt)
    invite = result.scalar_one_or_none()
    now = datetime.now(UTC)
    if invite is None:
        raise AppError(
            code="invalid_invite_code",
            message="Invalid or expired invite code.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    if invite.expires_at is not None and _as_utc(invite.expires_at) <= now:
        raise AppError(
            code="invalid_invite_code",
            message="Invalid or expired invite code.",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    upd = (
        update(InviteCode)
        .where(
            InviteCode.id == invite.id,
            InviteCode.used_count < InviteCode.max_uses,
        )
        .values(used_count=InviteCode.used_count + 1)
    )
    upd_result = await session.execute(upd)
    if upd_result.rowcount != 1:  # type: ignore[attr-defined]
        raise AppError(
            code="invalid_invite_code",
            message="Invalid or expired invite code.",
            status_code=status.HTTP_403_FORBIDDEN,
        )


async def register_user(
    session: AsyncSession,
    *,
    email: str,
    password: str,
    invite_code: str,
) -> User:
    """Register a new user after verifying and consuming a valid invite code."""
    normalized = normalize_email(email)
    existing = await session.execute(select(User.id).where(User.email == normalized))
    if existing.scalar_one_or_none() is not None:
        raise AppError(
            code="email_already_registered",
            message="An account with this email already exists.",
            status_code=status.HTTP_409_CONFLICT,
        )

    await _consume_invite_code(session, invite_code)
    user = User(
        email=normalized,
        password_hash=hash_password(password),
        role="user",
    )
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise AppError(
            code="email_already_registered",
            message="An account with this email already exists.",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc
    await session.refresh(user)
    return user


async def authenticate_user(
    session: AsyncSession,
    *,
    email: str,
    password: str,
) -> User:
    """Verify email and password, upgrading Argon2 parameters if needed."""
    normalized = normalize_email(email)
    result = await session.execute(select(User).where(User.email == normalized))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(password, user.password_hash):
        raise AppError(
            code="invalid_credentials",
            message="Invalid email or password.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        await session.commit()
        await session.refresh(user)
    return user


async def issue_session_tokens(
    session: AsyncSession,
    user: User,
    *,
    family_id: uuid.UUID | None = None,
) -> tuple[str, str]:
    """Issue a new access JWT and persist a hashed opaque refresh token."""
    settings = get_settings()
    access_token, _ = create_access_token(user.id, user.role)
    raw_refresh = generate_opaque_token()
    expires_at = datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days)
    row = RefreshToken(
        user_id=user.id,
        token_hash=hash_token(raw_refresh),
        family_id=family_id or uuid.uuid4(),
        expires_at=expires_at,
    )
    session.add(row)
    await session.commit()
    return access_token, raw_refresh


async def rotate_refresh_token(
    session: AsyncSession,
    raw_refresh_token: str,
) -> tuple[User, str, str]:
    """Rotate a valid refresh token. Replaying a revoked token revokes the entire family."""
    now = datetime.now(UTC)
    token_hash = hash_token(raw_refresh_token)
    result = await session.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise AppError(
            code="invalid_refresh_token",
            message="Session expired or invalid. Please sign in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if row.revoked_at is not None:
        # Refresh token reuse detected -> revoke every token in this session family.
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == row.family_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        await session.commit()
        raise AppError(
            code="refresh_token_reused",
            message="Session revoked due to token reuse. Please sign in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if _as_utc(row.expires_at) <= now:
        row.revoked_at = now
        await session.commit()
        raise AppError(
            code="refresh_token_expired",
            message="Session expired. Please sign in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    user_result = await session.execute(select(User).where(User.id == row.user_id))
    user = user_result.scalar_one_or_none()
    if user is None:
        row.revoked_at = now
        await session.commit()
        raise AppError(
            code="invalid_refresh_token",
            message="Session expired or invalid. Please sign in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    # Mark old token revoked before minting replacement in the same family.
    row.revoked_at = now
    access_token, new_raw_refresh = await issue_session_tokens(
        session,
        user,
        family_id=row.family_id,
    )
    return user, access_token, new_raw_refresh


async def revoke_refresh_token(session: AsyncSession, raw_refresh_token: str | None) -> None:
    """Revoke the provided refresh token family if it exists."""
    if not raw_refresh_token:
        return
    token_hash = hash_token(raw_refresh_token)
    result = await session.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    row = result.scalar_one_or_none()
    if row is None:
        return
    now = datetime.now(UTC)
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == row.family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=now)
    )
    await session.commit()
