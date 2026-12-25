"""Phase 2 tests: Argon2 auth, invite codes, refresh rotation/reuse, CSRF, rate limit, isolation."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.cookies import ACCESS_COOKIE_NAME, REFRESH_COOKIE_NAME
from app.auth.dependencies import get_owned_conversation, get_owned_document, require_role
from app.auth.service import create_invite_code
from app.core.config import get_settings
from app.core.csrf import CSRF_COOKIE_NAME, CSRF_HEADER_NAME
from app.core.errors import AppError
from app.core.rate_limit import InMemoryRateLimiter
from app.db.base import Base
from app.db.models import Conversation, Document, InviteCode, RefreshToken, User
from app.db.session import get_db_session
from app.main import create_app


@pytest.fixture
async def test_env(
    tmp_path: Path,
) -> AsyncIterator[tuple[AsyncClient, async_sessionmaker[AsyncSession]]]:
    db_path = tmp_path / "auth_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    app = create_app(rate_limiter=InMemoryRateLimiter())

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db

    # Expose a test admin route to verify role gating
    from fastapi import Depends

    @app.get("/api/v1/_test_admin")
    async def _admin_only(_u: User = Depends(require_role("admin"))) -> dict[str, bool]:
        return {"ok": True}

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost:8080") as client:
        yield client, factory

    await engine.dispose()


async def _mint_invite(
    factory: async_sessionmaker[AsyncSession],
    *,
    max_uses: int = 1,
    expires_in_days: int | None = 30,
) -> str:
    async with factory() as session:
        raw, _ = await create_invite_code(
            session,
            label="test",
            max_uses=max_uses,
            expires_in_days=expires_in_days,
        )
    return raw


@pytest.mark.asyncio
async def test_register_requires_valid_invite_code(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, factory = test_env

    # Unknown invite code -> 403
    bad = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "invite_code": "rp_invalid_code",
        },
    )
    assert bad.status_code == 403
    assert bad.json()["error"]["code"] == "invalid_invite_code"

    # Expired invite code -> 403
    expired_code = await _mint_invite(factory, max_uses=1, expires_in_days=1)
    async with factory() as session:
        invite = (await session.execute(select(InviteCode))).scalar_one()
        invite.expires_at = datetime.now(UTC) - timedelta(minutes=5)
        await session.commit()

    exp_resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "invite_code": expired_code,
        },
    )
    assert exp_resp.status_code == 403

    # Valid invite code (single use) -> 201
    code = await _mint_invite(factory, max_uses=1)
    ok = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "Alice@Example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    assert ok.status_code == 201
    body = ok.json()
    assert body["user"]["email"] == "alice@example.com"
    assert body["csrf_token"]
    assert ACCESS_COOKIE_NAME in ok.cookies
    assert REFRESH_COOKIE_NAME in ok.cookies
    assert CSRF_COOKIE_NAME in ok.cookies

    # Verify Argon2id hash stored in DB (never plaintext)
    async with factory() as session:
        user = (await session.execute(select(User))).scalar_one()
        assert user.password_hash.startswith("$argon2id$")

    # Exhausted invite code cannot be reused -> 403
    reused = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "bob@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    assert reused.status_code == 403


@pytest.mark.asyncio
async def test_login_me_and_admin_role(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, factory = test_env
    code = await _mint_invite(factory, max_uses=1)
    await client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )

    # /auth/me works with session cookie
    me = await client.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    # Regular user cannot access admin route -> 403
    admin = await client.get("/api/v1/_test_admin")
    assert admin.status_code == 403

    # Wrong password -> 401
    bad_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401
    assert bad_login.json()["error"]["code"] == "invalid_credentials"

    # Tampered access cookie -> 401
    client.cookies.set(ACCESS_COOKIE_NAME, "not.a.valid.jwt")
    unauth = await client.get("/api/v1/auth/me")
    assert unauth.status_code == 401


@pytest.mark.asyncio
async def test_refresh_rotation_reuse_detection_and_csrf(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, factory = test_env
    code = await _mint_invite(factory, max_uses=1)
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    csrf1 = reg.json()["csrf_token"]
    refresh1 = reg.cookies[REFRESH_COOKIE_NAME]

    # Missing CSRF header -> 403
    no_csrf = await client.post("/api/v1/auth/refresh")
    assert no_csrf.status_code == 403
    assert no_csrf.json()["error"]["code"] == "csrf_missing"

    # Mismatched CSRF header -> 403
    bad_csrf = await client.post(
        "/api/v1/auth/refresh",
        headers={CSRF_HEADER_NAME: "wrong-token"},
    )
    assert bad_csrf.status_code == 403
    assert bad_csrf.json()["error"]["code"] == "csrf_invalid"

    # Foreign Origin -> 403
    bad_origin = await client.post(
        "/api/v1/auth/refresh",
        headers={CSRF_HEADER_NAME: csrf1, "Origin": "https://evil.example"},
    )
    assert bad_origin.status_code == 403
    assert bad_origin.json()["error"]["code"] == "invalid_origin"

    # Valid refresh rotates token
    ref = await client.post(
        "/api/v1/auth/refresh",
        headers={CSRF_HEADER_NAME: csrf1, "Origin": "http://localhost:8080"},
    )
    assert ref.status_code == 200
    csrf2 = ref.json()["csrf_token"]
    refresh2 = ref.cookies[REFRESH_COOKIE_NAME]
    assert refresh2 != refresh1

    # Replaying old refresh token triggers family revocation -> 401
    client.cookies.set(REFRESH_COOKIE_NAME, refresh1, path="/api/v1/auth")
    replay = await client.post(
        "/api/v1/auth/refresh",
        headers={CSRF_HEADER_NAME: csrf2},
    )
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "refresh_token_reused"

    # Every token in the family must now be revoked (including refresh2)
    async with factory() as session:
        rows = (await session.execute(select(RefreshToken))).scalars().all()
        assert len(rows) == 2
        assert all(row.revoked_at is not None for row in rows)


@pytest.mark.asyncio
async def test_login_rate_limit_enforced(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, _ = test_env
    limit = get_settings().login_rate_limit_per_minute
    statuses = []
    for _ in range(limit + 1):
        resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
        )
        statuses.append(resp.status_code)
    assert statuses[-1] == 429
    assert all(s == 401 for s in statuses[:-1])


@pytest.mark.asyncio
async def test_cross_user_isolation_helpers(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, factory = test_env
    code = await _mint_invite(factory, max_uses=2)

    r1 = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "usera@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    user_a_id = uuid.UUID(r1.json()["user"]["id"])

    r2 = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "userb@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    user_b_id = uuid.UUID(r2.json()["user"]["id"])

    async with factory() as session:
        doc_a = Document(
            user_id=user_a_id,
            filename="secret.pdf",
            storage_key=f"{uuid.uuid4()}.pdf",
            sha256="a" * 64,
            page_count=3,
            file_size=1024,
            status="ready",
            progress=100,
        )
        conv_a = Conversation(user_id=user_a_id, title="Private chat")
        session.add_all([doc_a, conv_a])
        await session.commit()

        # Owner can read both
        assert (await get_owned_document(session, user_a_id, doc_a.id)).id == doc_a.id
        assert (await get_owned_conversation(session, user_a_id, conv_a.id)).id == conv_a.id

        # Another user gets 404 on both
        with pytest.raises(AppError) as doc_exc:
            await get_owned_document(session, user_b_id, doc_a.id)
        assert doc_exc.value.status_code == 404

        with pytest.raises(AppError) as conv_exc:
            await get_owned_conversation(session, user_b_id, conv_a.id)
        assert conv_exc.value.status_code == 404


@pytest.mark.asyncio
async def test_logout_revokes_session(
    test_env: tuple[AsyncClient, async_sessionmaker[AsyncSession]],
) -> None:
    client, factory = test_env
    code = await _mint_invite(factory, max_uses=1)
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "StrongPassword123!",
            "invite_code": code,
        },
    )
    csrf = reg.json()["csrf_token"]
    out = await client.post("/api/v1/auth/logout", headers={CSRF_HEADER_NAME: csrf})
    assert out.status_code == 200
    assert out.json() == {"status": "logged_out"}

    async with factory() as session:
        rows = (await session.execute(select(RefreshToken))).scalars().all()
        assert len(rows) == 1
        assert rows[0].revoked_at is not None
