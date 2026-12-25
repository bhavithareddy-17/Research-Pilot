"""arq background worker definition for PDF ingestion."""

import uuid
from typing import Any

import structlog
from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import dispose_engine, get_session_factory
from app.ingestion.pipeline import run_ingestion_pipeline

logger = structlog.get_logger(__name__)


async def ingest_document(ctx: dict[str, Any], document_id: str, user_id: str) -> str:
    """arq task entry point for ingesting a single PDF."""
    doc_uuid = uuid.UUID(document_id)
    user_uuid = uuid.UUID(user_id)
    factory = get_session_factory()
    async with factory() as session:
        doc = await run_ingestion_pipeline(
            session,
            document_id=doc_uuid,
            user_id=user_uuid,
            embedder=ctx.get("embedder"),
            vector_store=ctx.get("vector_store"),
            figure_describer=ctx.get("figure_describer"),
        )
    if doc is None:
        return "missing"
    return doc.status


async def startup(ctx: dict[str, Any]) -> None:
    from app.llm.gemini import GeminiClient, GeminiFigureDescriber
    from app.retrieval.ml_client import MLServiceClient
    from app.retrieval.qdrant_store import QdrantVectorStore

    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)
    logger.info("arq_worker_starting", env=settings.app_env)
    ctx.setdefault("embedder", MLServiceClient())
    ctx.setdefault("vector_store", QdrantVectorStore())
    if settings.gemini_api_key:
        ctx.setdefault("figure_describer", GeminiFigureDescriber(GeminiClient()))
    else:
        ctx.setdefault("figure_describer", None)


async def shutdown(_ctx: dict[str, Any]) -> None:
    await dispose_engine()
    logger.info("arq_worker_stopped")


class WorkerSettings:
    functions = [ingest_document]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 2
    job_timeout = 600
    max_tries = 3
