"""Health and readiness endpoints."""

import asyncio
import time
from typing import Any

import httpx
from fastapi import APIRouter, Response, status
from redis.asyncio import from_url as redis_from_url
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.schemas.health import DependencyCheck, HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


async def _check_postgres(timeout: float) -> DependencyCheck:
    start = time.perf_counter()
    try:
        async def _ping() -> None:
            factory = get_session_factory()
            async with factory() as session:
                await session.execute(text("SELECT 1"))

        await asyncio.wait_for(_ping(), timeout=timeout)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return DependencyCheck(status="ok", latency_ms=elapsed_ms)
    except Exception as exc:
        return DependencyCheck(
            status="error",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            error=type(exc).__name__,
        )


async def _check_redis(timeout: float) -> DependencyCheck:
    settings = get_settings()
    start = time.perf_counter()
    client: Any = None
    try:
        client = redis_from_url(  # type: ignore[no-untyped-call]
            settings.redis_url,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
        await asyncio.wait_for(client.ping(), timeout=timeout)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return DependencyCheck(status="ok", latency_ms=elapsed_ms)
    except Exception as exc:
        return DependencyCheck(
            status="error",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            error=type(exc).__name__,
        )
    finally:
        if client is not None:
            await client.aclose()


async def _check_http(url: str, timeout: float) -> DependencyCheck:
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return DependencyCheck(status="ok", latency_ms=elapsed_ms)
    except Exception as exc:
        return DependencyCheck(
            status="error",
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            error=type(exc).__name__,
        )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness probe: returns ok if the API process is running."""
    return HealthResponse(status="ok", service="api")


@router.get("/ready", response_model=ReadyResponse)
async def ready(response: Response) -> ReadyResponse:
    """Readiness probe: checks Postgres + Qdrant (+ Redis & ML when not in LITE_MODE)."""
    settings = get_settings()
    timeout = settings.readiness_timeout_seconds

    qdrant_url = f"{settings.qdrant_url.rstrip('/')}/readyz"
    if settings.lite_mode:
        pg_check, qdrant_check = await asyncio.gather(
            _check_postgres(timeout),
            _check_http(qdrant_url, timeout),
        )
        checks = {"postgres": pg_check, "qdrant": qdrant_check}
    else:
        pg_check, redis_check, qdrant_check, ml_check = await asyncio.gather(
            _check_postgres(timeout),
            _check_redis(timeout),
            _check_http(qdrant_url, timeout),
            _check_http(f"{settings.ml_service_url.rstrip('/')}/health", timeout),
        )
        checks = {
            "postgres": pg_check,
            "redis": redis_check,
            "qdrant": qdrant_check,
            "ml": ml_check,
        }

    all_ok = all(check.status == "ok" for check in checks.values())
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(status="ready" if all_ok else "not_ready", checks=checks)
