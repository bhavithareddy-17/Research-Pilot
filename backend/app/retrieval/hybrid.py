"""Hybrid retrieval pipeline: dense + sparse -> RRF(k=60) -> rerank -> parent dedupe."""

import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document
from app.retrieval.ml_client import MLClient
from app.retrieval.qdrant_store import VectorHit

RRF_K = 60


class SearchableVectorStore(Protocol):
    async def search_dense(
        self,
        *,
        user_id: uuid.UUID,
        vector: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]: ...

    async def search_sparse(
        self,
        *,
        user_id: uuid.UUID,
        indices: list[int],
        values: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]: ...


@dataclass(slots=True)
class RetrievalResultItem:
    chunk_id: uuid.UUID
    parent_id: uuid.UUID | None
    document_id: uuid.UUID
    document_title: str
    type: str
    page: int
    section: str | None
    snippet: str
    parent_text: str
    bboxes: list[dict[str, Any]] = field(default_factory=list)
    score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None


@dataclass(slots=True)
class HybridSearchOutput:
    query: str
    dense: list[RetrievalResultItem]
    sparse: list[RetrievalResultItem]
    fused: list[RetrievalResultItem]
    reranked: list[RetrievalResultItem]
    evidence: list[RetrievalResultItem]  # deduplicated by parent_id for LLM answering


def reciprocal_rank_fusion(
    dense_hits: list[VectorHit],
    sparse_hits: list[VectorHit],
    *,
    k: int = RRF_K,
    preferred_type: str | None = None,
    type_boost: float = 1.25,
) -> list[tuple[VectorHit, float, int | None, int | None]]:
    """Fuse dense and sparse hit lists using Reciprocal Rank Fusion (default k=60)."""
    scores: dict[uuid.UUID, float] = {}
    hits_by_id: dict[uuid.UUID, VectorHit] = {}
    dense_ranks: dict[uuid.UUID, int] = {}
    sparse_ranks: dict[uuid.UUID, int] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        hits_by_id.setdefault(hit.chunk_id, hit)
        dense_ranks[hit.chunk_id] = rank
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)

    for rank, hit in enumerate(sparse_hits, start=1):
        hits_by_id.setdefault(hit.chunk_id, hit)
        sparse_ranks[hit.chunk_id] = rank
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)

    if preferred_type:
        for cid, hit in hits_by_id.items():
            if hit.type == preferred_type:
                scores[cid] *= type_boost

    ordered_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [
        (hits_by_id[cid], scores[cid], dense_ranks.get(cid), sparse_ranks.get(cid))
        for cid in ordered_ids
    ]


def ensure_paper_coverage(
    items: list[RetrievalResultItem],
    *,
    selected_document_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[RetrievalResultItem]:
    """For comparisons, guarantee at least 1 top hit from each selected paper when present."""
    if not selected_document_ids or len(selected_document_ids) < 2 or len(items) <= 1:
        return items[:limit]

    picked: list[RetrievalResultItem] = []
    seen_chunks: set[uuid.UUID] = set()
    # First pass: best-scoring chunk from each selected document
    for doc_id in selected_document_ids:
        for item in items:
            if item.document_id == doc_id and item.chunk_id not in seen_chunks:
                picked.append(item)
                seen_chunks.add(item.chunk_id)
                break
        if len(picked) >= limit:
            break

    # Second pass: fill remaining slots by score order
    for item in items:
        if len(picked) >= limit:
            break
        if item.chunk_id not in seen_chunks:
            picked.append(item)
            seen_chunks.add(item.chunk_id)
    return picked


def deduplicate_by_parent(items: list[RetrievalResultItem]) -> list[RetrievalResultItem]:
    """Keep the highest-ranked hit per parent_id so parent text is sent only once."""
    seen: set[uuid.UUID] = set()
    deduped: list[RetrievalResultItem] = []
    for item in items:
        key = item.parent_id or item.chunk_id
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


async def _hydrate_hits(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    hits: list[tuple[VectorHit, float, int | None, int | None]],
) -> list[RetrievalResultItem]:
    if not hits:
        return []
    chunk_ids = list({h[0].chunk_id for h in hits})
    parent_ids = list({h[0].parent_id for h in hits if h[0].parent_id is not None})
    doc_ids = list({h[0].document_id for h in hits})

    # Always filter PostgreSQL hydration strictly by user_id as well.
    chunk_rows = (
        await session.execute(
            select(Chunk).where(Chunk.id.in_(chunk_ids), Chunk.user_id == user_id)
        )
    ).scalars().all()
    chunks_by_id = {c.id: c for c in chunk_rows}

    parents_by_id: dict[uuid.UUID, Chunk] = {}
    if parent_ids:
        parent_rows = (
            await session.execute(
                select(Chunk).where(Chunk.id.in_(parent_ids), Chunk.user_id == user_id)
            )
        ).scalars().all()
        parents_by_id = {p.id: p for p in parent_rows}

    doc_rows = (
        await session.execute(
            select(Document).where(Document.id.in_(doc_ids), Document.user_id == user_id)
        )
    ).scalars().all()
    titles_by_id = {d.id: (d.title or d.filename) for d in doc_rows}

    items: list[RetrievalResultItem] = []
    for hit, score, d_rank, s_rank in hits:
        chunk = chunks_by_id.get(hit.chunk_id)
        if chunk is None:
            continue
        parent = parents_by_id.get(chunk.parent_id) if chunk.parent_id else None
        items.append(
            RetrievalResultItem(
                chunk_id=chunk.id,
                parent_id=chunk.parent_id,
                document_id=chunk.document_id,
                document_title=titles_by_id.get(chunk.document_id, "Untitled paper"),
                type=chunk.type,
                page=chunk.page,
                section=chunk.section,
                snippet=chunk.text,
                parent_text=parent.text if parent else chunk.text,
                bboxes=list(chunk.bboxes or []),
                score=round(score, 6),
                dense_rank=d_rank,
                sparse_rank=s_rank,
            )
        )
    return items


class HybridRetriever:
    """Orchestrates dense + sparse search, RRF(k=60), reranking, and parent deduplication."""

    def __init__(self, *, ml_client: MLClient, vector_store: SearchableVectorStore) -> None:
        self._ml = ml_client
        self._store = vector_store

    async def search(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        preferred_type: str | None = None,
        ensure_coverage: bool = False,
        dense_limit: int = 40,
        sparse_limit: int = 40,
        rerank_candidates: int = 20,
        top_k: int = 8,
    ) -> HybridSearchOutput:
        embeddings = await self._ml.embed_texts([query])
        dense_vec, sparse_indices, sparse_values = embeddings[0]

        dense_hits = await self._store.search_dense(
            user_id=user_id,
            vector=dense_vec,
            document_ids=document_ids,
            limit=dense_limit,
        )
        sparse_hits = await self._store.search_sparse(
            user_id=user_id,
            indices=sparse_indices,
            values=sparse_values,
            document_ids=document_ids,
            limit=sparse_limit,
        )

        # If asking about figures or tables, fetch a dedicated slice so none get buried
        if preferred_type in ("figure", "table"):
            typed_dense = await self._store.search_dense(
                user_id=user_id,
                vector=dense_vec,
                document_ids=document_ids,
                chunk_type=preferred_type,
                limit=10,
            )
            seen_d = {h.chunk_id for h in dense_hits}
            for h in typed_dense:
                if h.chunk_id not in seen_d:
                    dense_hits.append(h)

        fused_raw = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=RRF_K,
            preferred_type=preferred_type,
        )

        dense_items = await _hydrate_hits(
            session,
            user_id=user_id,
            hits=[(h, h.score, i + 1, None) for i, h in enumerate(dense_hits[:rerank_candidates])],
        )
        sparse_items = await _hydrate_hits(
            session,
            user_id=user_id,
            hits=[
                (h, h.score, None, i + 1) for i, h in enumerate(sparse_hits[:rerank_candidates])
            ],
        )
        fused_items = await _hydrate_hits(
            session,
            user_id=user_id,
            hits=fused_raw[:rerank_candidates],
        )

        reranked_items: list[RetrievalResultItem] = []
        if fused_items:
            rerank_scores = await self._ml.rerank(
                query,
                [item.snippet for item in fused_items],
                top_k=len(fused_items),
            )
            for rr in rerank_scores:
                if 0 <= rr.index < len(fused_items):
                    base = fused_items[rr.index]
                    reranked_items.append(
                        RetrievalResultItem(
                            chunk_id=base.chunk_id,
                            parent_id=base.parent_id,
                            document_id=base.document_id,
                            document_title=base.document_title,
                            type=base.type,
                            page=base.page,
                            section=base.section,
                            snippet=base.snippet,
                            parent_text=base.parent_text,
                            bboxes=base.bboxes,
                            score=round(rr.score, 6),
                            dense_rank=base.dense_rank,
                            sparse_rank=base.sparse_rank,
                        )
                    )

        if ensure_coverage:
            kept = ensure_paper_coverage(
                reranked_items,
                selected_document_ids=document_ids,
                limit=top_k,
            )
        else:
            kept = reranked_items[:top_k]

        evidence = deduplicate_by_parent(kept)
        return HybridSearchOutput(
            query=query,
            dense=dense_items,
            sparse=sparse_items,
            fused=fused_items,
            reranked=kept,
            evidence=evidence,
        )
