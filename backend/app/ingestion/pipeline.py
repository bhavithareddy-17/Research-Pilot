"""End-to-end document ingestion pipeline with retry-safe cleanup."""

import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import structlog
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.ingestion.chunker import ChunkDraft, build_parent_child_chunks, estimate_tokens
from app.ingestion.figures import (
    CaptionFallbackDescriber,
    FigureDescriber,
    describe_figure_with_cache,
)
from app.ingestion.parser import parse_pdf
from app.ingestion.storage import resolve_storage_path

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class EmbeddedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    parent_id: uuid.UUID | None
    user_id: uuid.UUID
    type: str
    page: int
    section: str | None
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class EmbeddingBackend(Protocol):
    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]:
        ...


class VectorStore(Protocol):
    async def upsert_chunks(self, items: list[EmbeddedChunk]) -> None: ...

    async def delete_document(self, *, user_id: uuid.UUID, document_id: uuid.UUID) -> None: ...


class NoOpVectorStore:
    """Placeholder vector store replaced by QdrantVectorStore in Phase 4."""

    async def upsert_chunks(self, items: list[EmbeddedChunk]) -> None:
        return None

    async def delete_document(self, *, user_id: uuid.UUID, document_id: uuid.UUID) -> None:
        return None


def _draft_to_orm(draft: ChunkDraft, *, document_id: uuid.UUID, user_id: uuid.UUID) -> Chunk:
    return Chunk(
        id=draft.id,
        document_id=document_id,
        user_id=user_id,
        parent_id=draft.parent_id,
        chunk_index=draft.chunk_index,
        type=draft.type,
        page=draft.page,
        section=draft.section,
        text=draft.text,
        token_count=draft.token_count,
        bboxes=draft.bboxes,
        image_hash=draft.image_hash,
    )


async def _set_status(
    session: AsyncSession,
    doc: Document,
    *,
    status: str,
    progress: int,
    error: str | None = None,
    title: str | None = None,
    page_count: int | None = None,
) -> None:
    doc.status = status
    doc.progress = progress
    doc.error = error
    if title and not doc.title:
        doc.title = title
    if page_count is not None:
        doc.page_count = page_count
    await session.commit()


async def _cleanup_partial_data(
    session: AsyncSession,
    *,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    vector_store: VectorStore | None,
) -> None:
    """Remove any partial chunks and vectors for a document before retry or after failure."""
    await session.execute(
        delete(Chunk).where(Chunk.document_id == document_id, Chunk.user_id == user_id)
    )
    await session.commit()
    if vector_store is not None:
        await vector_store.delete_document(user_id=user_id, document_id=document_id)


async def run_ingestion_pipeline(
    session: AsyncSession,
    *,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    upload_dir: str | None = None,
    figure_describer: FigureDescriber | None = None,
    embedder: EmbeddingBackend | None = None,
    vector_store: VectorStore | None = None,
    embed_batch_size: int = 32,
) -> Document | None:
    """Run queued -> parsing -> describing -> embedding -> ready with zero partial state."""
    settings = get_settings()
    describer = figure_describer or CaptionFallbackDescriber()
    store = vector_store or NoOpVectorStore()

    result = await session.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        logger.info("ingestion_document_missing", document_id=str(document_id))
        return None

    try:
        # Retry safety: wipe any partial rows/vectors from previous attempts.
        await _cleanup_partial_data(
            session,
            document_id=document_id,
            user_id=user_id,
            vector_store=store,
        )

        # Stage 1: Parsing
        await _set_status(session, doc, status="parsing", progress=15)
        pdf_path = resolve_storage_path(doc.storage_key, upload_dir)
        if not pdf_path.exists():
            raise FileNotFoundError("Stored PDF file is missing.")
        pdf_bytes = pdf_path.read_bytes()
        parsed = parse_pdf(pdf_bytes, max_figures=settings.max_figures_per_paper)

        parents, children = build_parent_child_chunks(parsed.elements)
        if not children:
            raise ValueError(
                "No extractable text was found in this PDF. Scanned PDFs are not supported."
            )

        # Stage 2: Describing figures (cached by image hash, capped at max_figures_per_paper)
        await _set_status(
            session,
            doc,
            status="describing",
            progress=45,
            title=parsed.title,
            page_count=parsed.page_count,
        )
        parent_by_id = {p.id: p for p in parents}
        fig_seen = 0
        for child in children:
            if child.type != "figure" or child.image_bytes is None:
                continue
            if fig_seen >= settings.max_figures_per_paper:
                continue
            fig_seen += 1
            enriched = await describe_figure_with_cache(
                session,
                user_id=user_id,
                image_bytes=child.image_bytes,
                image_ext=child.image_ext or "png",
                caption=child.caption,
                page=child.page,
                describer=describer,
            )
            child.text = enriched
            child.token_count = estimate_tokens(enriched)
            if child.parent_id is not None and child.parent_id in parent_by_id:
                parent_by_id[child.parent_id].text = enriched
                parent_by_id[child.parent_id].token_count = child.token_count

        # Persist parent chunks first so self-referential FK parent_id always exists.
        for parent in parents:
            session.add(_draft_to_orm(parent, document_id=document_id, user_id=user_id))
        await session.flush()
        for child in children:
            session.add(_draft_to_orm(child, document_id=document_id, user_id=user_id))
        await session.commit()

        # Stage 3: Embedding & Qdrant upsert (batch children with deterministic IDs)
        await _set_status(session, doc, status="embedding", progress=75)
        if embedder is not None:
            for i in range(0, len(children), embed_batch_size):
                batch = children[i : i + embed_batch_size]
                vectors = await embedder.embed_texts([c.text for c in batch])
                embedded_items = [
                    EmbeddedChunk(
                        chunk_id=chunk.id,
                        document_id=document_id,
                        parent_id=chunk.parent_id,
                        user_id=user_id,
                        type=chunk.type,
                        page=chunk.page,
                        section=chunk.section,
                        dense=vec[0],
                        sparse_indices=vec[1],
                        sparse_values=vec[2],
                    )
                    for chunk, vec in zip(batch, vectors, strict=True)
                ]
                await store.upsert_chunks(embedded_items)

        # Stage 4: Ready
        await _set_status(session, doc, status="ready", progress=100, error=None)
        logger.info(
            "ingestion_completed",
            document_id=str(document_id),
            page_count=parsed.page_count,
            parents=len(parents),
            children=len(children),
        )
        return doc
    except Exception as exc:
        logger.exception(
            "ingestion_failed",
            document_id=str(document_id),
            exc_type=type(exc).__name__,
        )
        await session.rollback()
        try:
            await _cleanup_partial_data(
                session,
                document_id=document_id,
                user_id=user_id,
                vector_store=store,
            )
        except Exception:
            await session.rollback()

        err_msg = str(exc).strip()[:500] or f"Ingestion failed ({type(exc).__name__})."
        refreshed = await session.execute(
            select(Document).where(Document.id == document_id, Document.user_id == user_id)
        )
        failed_doc = refreshed.scalar_one_or_none()
        if failed_doc is not None:
            await _set_status(session, failed_doc, status="failed", progress=0, error=err_msg)
        return failed_doc


class JobQueue(Protocol):
    async def enqueue_ingestion(self, *, document_id: uuid.UUID, user_id: uuid.UUID) -> str: ...

    async def cancel_ingestion(self, *, document_id: uuid.UUID) -> None: ...


class ArqJobQueue:
    """Thin arq Redis job queue wrapper."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    async def enqueue_ingestion(self, *, document_id: uuid.UUID, user_id: uuid.UUID) -> str:
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(self._redis_url))
        try:
            job_id = f"ingest:{document_id}"
            await pool.enqueue_job(
                "ingest_document",
                str(document_id),
                str(user_id),
                _job_id=job_id,
            )
            return job_id
        finally:
            await pool.aclose()

    async def cancel_ingestion(self, *, document_id: uuid.UUID) -> None:
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(self._redis_url))
        try:
            job_id = f"ingest:{document_id}"
            await pool.delete(f"arq:job:{job_id}")
            await pool.zrem("arq:queue", job_id)
        finally:
            await pool.aclose()


class InMemoryJobQueue:
    """No-op job recorder for tests."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[uuid.UUID, uuid.UUID]] = []
        self.cancelled: list[uuid.UUID] = []

    async def enqueue_ingestion(self, *, document_id: uuid.UUID, user_id: uuid.UUID) -> str:
        self.enqueued.append((document_id, user_id))
        return f"ingest:{document_id}"

    async def cancel_ingestion(self, *, document_id: uuid.UUID) -> None:
        self.cancelled.append(document_id)


def _ignore_unused(_: Any) -> None:
    return None
