"""JWT access token and opaque refresh token helpers."""

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from jwt import InvalidTokenError

from app.core.config import get_settings

JWT_ALGORITHM = "HS256"


@dataclass(frozen=True, slots=True)
class AccessTokenPayload:
    user_id: uuid.UUID
    role: str
    expires_at: datetime


def hash_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of an opaque token or invite code."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_opaque_token() -> str:
    """Generate a high-entropy opaque token."""
    return secrets.token_urlsafe(48)


def create_access_token(user_id: uuid.UUID, role: str) -> tuple[str, datetime]:
    """Create a short-lived signed JWT access token."""
    settings = get_settings()
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=settings.access_token_expire_minutes)
    claims = {
        "sub": str(user_id),
        "role": role,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": str(uuid.uuid4()),
    }
    token = jwt.encode(claims, settings.secret_key, algorithm=JWT_ALGORITHM)
    return token, expires_at


def decode_access_token(token: str) -> AccessTokenPayload | None:
    """Validate and decode an access JWT; return None on any error."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "exp", "type", "role"]},
        )
    except InvalidTokenError:
        return None
    if payload.get("type") != "access":
        return None
    try:
        user_id = uuid.UUID(str(payload["sub"]))
        exp_ts = int(payload["exp"])
    except (ValueError, TypeError):
        return None
    return AccessTokenPayload(
        user_id=user_id,
        role=str(payload["role"]),
        expires_at=datetime.fromtimestamp(exp_ts, tz=UTC),
    )
