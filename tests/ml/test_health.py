"""Phase 1 ML service health endpoint tests."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_ml_health_and_ready() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health_resp = await client.get("/health")
        ready_resp = await client.get("/ready")
    assert health_resp.status_code == 200
    assert ready_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "ml"
    assert body["embed_model"] == "BAAI/bge-m3"
