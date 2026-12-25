"""Phase 1 backend tests: health, readiness, error envelope, request IDs, and migrations."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from alembic.config import Config
from httpx import ASGITransport, AsyncClient

from alembic import command
from app.core.errors import AppError
from app.main import create_app
from app.schemas.health import DependencyCheck


@pytest.mark.asyncio
async def test_health_endpoint_and_request_id() -> None:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "api"}
    assert "x-request-id" in resp.headers


@pytest.mark.asyncio
async def test_ready_endpoint_all_ok() -> None:
    app = create_app()
    ok = DependencyCheck(status="ok", latency_ms=1.0)
    with (
        patch("app.api.health._check_postgres", new=AsyncMock(return_value=ok)),
        patch("app.api.health._check_redis", new=AsyncMock(return_value=ok)),
        patch("app.api.health._check_http", new=AsyncMock(return_value=ok)),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert set(body["checks"].keys()) == {"postgres", "redis", "qdrant", "ml"}


@pytest.mark.asyncio
async def test_ready_endpoint_degraded_returns_503() -> None:
    app = create_app()
    ok = DependencyCheck(status="ok", latency_ms=1.0)
    err = DependencyCheck(status="error", latency_ms=5.0, error="ConnectError")
    with (
        patch("app.api.health._check_postgres", new=AsyncMock(return_value=ok)),
        patch("app.api.health._check_redis", new=AsyncMock(return_value=err)),
        patch("app.api.health._check_http", new=AsyncMock(return_value=ok)),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["redis"]["status"] == "error"


@pytest.mark.asyncio
async def test_unified_error_envelope_for_app_error() -> None:
    app = create_app()

    @app.get("/api/v1/_test_error")
    async def _boom() -> None:
        raise AppError(code="sample_error", message="Something went wrong.", status_code=418)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/_test_error", headers={"X-Request-ID": "req-123"})
    assert resp.status_code == 418
    body = resp.json()
    assert body == {
        "error": {
            "code": "sample_error",
            "message": "Something went wrong.",
            "request_id": "req-123",
            "details": {},
        }
    }


@pytest.mark.asyncio
async def test_openapi_schema_exposed() -> None:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/openapi.json")
    assert resp.status_code == 200
    assert resp.json()["info"]["title"] == "ResearchPilot"


def test_alembic_upgrade_and_downgrade_sqlite(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[2] / "backend"
    db_file = tmp_path / "migration_test.db"
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")

    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    assert db_file.exists()
