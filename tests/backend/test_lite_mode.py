"""Tests for LITE_MODE (Vercel + Render Free + Neon + Qdrant Cloud)."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings, get_settings
from app.main import create_app
from app.retrieval.lite import LITE_DENSE_DIM, LiteMLClient, _sparse_vector
from app.schemas.health import DependencyCheck


def test_neon_database_url_normalization() -> None:
    s1 = Settings(
        database_url="postgres://u:p@ep-abc.neon.tech/neondb?sslmode=require&channel_binding=require"
    )
    assert s1.database_url.startswith("postgresql+asyncpg://")
    cleaned, connect_args = s1.asyncpg_connect_url_and_ssl
    assert "sslmode=" not in cleaned
    assert "channel_binding=" not in cleaned
    assert connect_args == {"ssl": "require"}

    s2 = Settings(database_url="postgresql://u:p@host:5432/db")
    assert s2.database_url == "postgresql+asyncpg://u:p@host:5432/db"
    assert s2.asyncpg_connect_url_and_ssl[1] == {}


@pytest.mark.asyncio
async def test_lite_ml_client_embed_rerank_verify_without_key() -> None:
    client = LiteMLClient(api_key="")
    embs = await client.embed_texts(["hybrid retrieval improves recall", "unrelated banana text"])
    assert len(embs) == 2
    assert len(embs[0][0]) == LITE_DENSE_DIM
    assert len(embs[0][1]) > 0
    assert _sparse_vector("hybrid retrieval")[0]

    ranked = await client.rerank(
        "hybrid recall",
        ["banana pie", "hybrid retrieval boosts recall"],
        top_k=1,
    )
    assert ranked[0].index == 1

    verified = await client.verify_pairs(
        [
            ("Hybrid retrieval improves recall.", "Hybrid retrieval improves recall."),
            ("Hybrid retrieval improves recall.", "Cats sleep on sofas all afternoon."),
        ]
    )
    assert verified[0].label == "entailment"
    assert verified[1].label == "neutral"


@pytest.mark.asyncio
async def test_lite_mode_ready_checks_postgres_and_qdrant_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITE_MODE", "true")
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    try:
        app = create_app()
        ok = DependencyCheck(status="ok", latency_ms=1.0)
        with (
            patch("app.api.health._check_postgres", new=AsyncMock(return_value=ok)),
            patch("app.api.health._check_http", new=AsyncMock(return_value=ok)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                resp = await c.get("/api/v1/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert set(body["checks"].keys()) == {"postgres", "qdrant"}
    finally:
        get_settings.cache_clear()
