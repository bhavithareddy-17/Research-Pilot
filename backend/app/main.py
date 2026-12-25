"""FastAPI application factory and entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.router import api_v1_router
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.core.rate_limit import InMemoryRateLimiter, RateLimiter, RedisRateLimiter
from app.core.security_headers import SecurityHeadersMiddleware
from app.db.session import dispose_engine
from app.ingestion.pipeline import ArqJobQueue, JobQueue, VectorStore
from app.llm.gemini import GeminiClient
from app.llm.quota import InMemoryQuotaTracker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.lite import LITE_DENSE_DIM, InProcessJobQueue, LiteMLClient
from app.retrieval.ml_client import MLClient, MLServiceClient
from app.retrieval.qdrant_store import QdrantVectorStore

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logger.info("api_starting", env=settings.app_env, app_name=settings.app_name)
    yield
    limiter = getattr(app.state, "rate_limiter", None)
    if isinstance(limiter, RedisRateLimiter):
        await limiter.close()
    gemini = getattr(app.state, "gemini_client", None)
    if isinstance(gemini, GeminiClient):
        await gemini.close()
    await dispose_engine()
    logger.info("api_stopped")


def create_app(
    *,
    rate_limiter: RateLimiter | None = None,
    job_queue: JobQueue | None = None,
    vector_store: VectorStore | None = None,
    ml_client: MLClient | None = None,
    retriever: HybridRetriever | None = None,
    gemini_client: GeminiClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    settings.validate_production_safety()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        openapi_url="/api/v1/openapi.json",
        docs_url="/api/v1/docs",
        redoc_url="/api/v1/redoc",
        lifespan=lifespan,
    )

    if settings.lite_mode:
        lite_ml = LiteMLClient()
        resolved_ml: MLClient = ml_client or lite_ml
        resolved_store: VectorStore = vector_store or QdrantVectorStore(dense_dim=LITE_DENSE_DIM)
        app.state.rate_limiter = rate_limiter or InMemoryRateLimiter()
        app.state.job_queue = job_queue or InProcessJobQueue(
            embedder=lite_ml,
            vector_store=resolved_store,
        )
        app.state.gemini_client = gemini_client or GeminiClient(
            quota_tracker=InMemoryQuotaTracker()
        )
    else:
        resolved_store = vector_store or QdrantVectorStore()
        resolved_ml = ml_client or MLServiceClient()
        app.state.rate_limiter = rate_limiter or RedisRateLimiter(settings.redis_url)
        app.state.job_queue = job_queue or ArqJobQueue(settings.redis_url)
        app.state.gemini_client = gemini_client or GeminiClient()

    app.state.vector_store = resolved_store
    app.state.ml_client = resolved_ml
    app.state.retriever = retriever or HybridRetriever(
        ml_client=resolved_ml,
        vector_store=resolved_store,  # type: ignore[arg-type]
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestContextMiddleware)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
        )

    register_exception_handlers(app)
    app.include_router(api_v1_router)
    # Also expose root /health and /ready for convenience / container probes
    app.include_router(health_router, include_in_schema=False)

    return app


app = create_app()
