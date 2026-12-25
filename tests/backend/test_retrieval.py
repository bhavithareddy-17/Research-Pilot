"""Phase 4 tests: Qdrant user_id filter, RRF k=60, parent dedupe, coverage, /api/v1/search."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.service import create_invite_code
from app.core.csrf import CSRF_HEADER_NAME
from app.core.rate_limit import InMemoryRateLimiter
from app.db.base import Base
from app.db.models import Chunk, Document
from app.db.session import get_db_session
from app.ingestion.pipeline import EmbeddedChunk, InMemoryJobQueue
from app.main import create_app
from app.retrieval.hybrid import (
    HybridRetriever,
    RetrievalResultItem,
    deduplicate_by_parent,
    ensure_paper_coverage,
    reciprocal_rank_fusion,
)
from app.retrieval.ml_client import NLIVerification, RerankItem
from app.retrieval.qdrant_store import VectorHit, build_user_filter, stable_point_id


class _FakeMLClient:
    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]:
        return [([0.1, 0.2, 0.3], [1, 2], [0.9, 0.5]) for _ in texts]

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankItem]:
        ranked = [
            RerankItem(index=i, score=2.0 if "best" in doc.lower() else 0.5 - i * 0.01)
            for i, doc in enumerate(documents)
        ]
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_k] if top_k is not None else ranked

    async def verify_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIVerification]:
        return [
            NLIVerification(entailment=0.9, neutral=0.08, contradiction=0.02, label="entailment")
            for _ in pairs
        ]


class _FakeSearchStore:
    def __init__(self) -> None:
        self.records: list[tuple[uuid.UUID, VectorHit]] = []
        self.queried_user_ids: list[uuid.UUID] = []

    def seed(self, user_id: uuid.UUID, hit: VectorHit) -> None:
        self.records.append((user_id, hit))

    async def upsert_chunks(self, items: list[EmbeddedChunk]) -> None:
        return None

    async def delete_document(self, *, user_id: uuid.UUID, document_id: uuid.UUID) -> None:
        self.records = [
            (uid, h)
            for uid, h in self.records
            if not (uid == user_id and h.document_id == document_id)
        ]

    async def search_dense(
        self,
        *,
        user_id: uuid.UUID,
        vector: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]:
        self.queried_user_ids.append(user_id)
        return [
            h
            for uid, h in self.records
            if uid == user_id
            and (not document_ids or h.document_id in document_ids)
            and (not chunk_type or h.type == chunk_type)
        ][:limit]

    async def search_sparse(
        self,
        *,
        user_id: uuid.UUID,
        indices: list[int],
        values: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]:
        self.queried_user_ids.append(user_id)
        hits = [
            h
            for uid, h in self.records
            if uid == user_id
            and (not document_ids or h.document_id in document_ids)
            and (not chunk_type or h.type == chunk_type)
        ]
        return list(reversed(hits))[:limit]


def test_build_user_filter_always_contains_user_id() -> None:
    uid = uuid.uuid4()
    did = uuid.uuid4()
    flt = build_user_filter(user_id=uid, document_ids=[did], chunk_type="table")
    assert flt.must is not None
    keys = {cond.key for cond in flt.must}  # type: ignore[union-attr]
    assert keys == {"user_id", "document_id", "type"}
    user_cond = next(c for c in flt.must if c.key == "user_id")  # type: ignore[union-attr]
    assert user_cond.match.value == str(uid)  # type: ignore[union-attr]


def test_stable_point_id_is_deterministic() -> None:
    cid = uuid.uuid4()
    assert stable_point_id(cid) == stable_point_id(cid)


def test_rrf_k60_math_and_type_boost() -> None:
    d_id = uuid.uuid4()
    h1 = VectorHit(uuid.uuid4(), d_id, None, "text", 1, "Intro", 0.9)
    h2 = VectorHit(uuid.uuid4(), d_id, None, "table", 2, "Results", 0.8)
    fused = reciprocal_rank_fusion([h1, h2], [h2, h1], k=60)
    # h1: 1/61 + 1/62 ; h2: 1/62 + 1/61 -> exact tie
    assert abs(fused[0][1] - fused[1][1]) < 1e-12

    boosted = reciprocal_rank_fusion([h1, h2], [h2, h1], k=60, preferred_type="table")
    assert boosted[0][0].chunk_id == h2.chunk_id
    assert boosted[0][1] > boosted[1][1]


def test_comparison_coverage_and_parent_dedupe() -> None:
    doc1, doc2 = uuid.uuid4(), uuid.uuid4()
    p1 = uuid.uuid4()
    items = [
        RetrievalResultItem(
            uuid.uuid4(), p1, doc1, "Paper A", "text", 1, None, "a1", "P1", score=9.0
        ),
        RetrievalResultItem(
            uuid.uuid4(), p1, doc1, "Paper A", "text", 1, None, "a2", "P1", score=8.0
        ),
        RetrievalResultItem(
            uuid.uuid4(), None, doc2, "Paper B", "text", 2, None, "b1", "B1", score=1.0
        ),
    ]
    covered = ensure_paper_coverage(items, selected_document_ids=[doc1, doc2], limit=2)
    assert {c.document_id for c in covered} == {doc1, doc2}

    deduped = deduplicate_by_parent(items)
    assert len(deduped) == 2
    assert deduped[0].snippet == "a1"


@pytest.mark.asyncio
async def test_search_api_stages_and_cross_user_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "search_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    store = _FakeSearchStore()
    ml_client = _FakeMLClient()
    retriever = HybridRetriever(ml_client=ml_client, vector_store=store)
    app = create_app(
        rate_limiter=InMemoryRateLimiter(),
        job_queue=InMemoryJobQueue(),
        vector_store=store,
        ml_client=ml_client,
        retriever=retriever,
    )

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost:8080") as client:
        # Register User A & User B
        async with factory() as session:
            code, _ = await create_invite_code(session, label="t", max_uses=2)
        ra = await client.post(
            "/api/v1/auth/register",
            json={"email": "a@example.com", "password": "StrongPassword123!", "invite_code": code},
        )
        user_a = uuid.UUID(ra.json()["user"]["id"])
        csrf_a = str(ra.json()["csrf_token"])

        rb = await client.post(
            "/api/v1/auth/register",
            json={"email": "b@example.com", "password": "StrongPassword123!", "invite_code": code},
        )
        user_b = uuid.UUID(rb.json()["user"]["id"])
        csrf_b = str(rb.json()["csrf_token"])

        # Seed User A doc + parent/child chunks + User B doc
        doc_a_id = uuid.uuid4()
        parent_id = uuid.uuid4()
        c1_id, c2_id = uuid.uuid4(), uuid.uuid4()
        async with factory() as session:
            session.add(
                Document(
                    id=doc_a_id,
                    user_id=user_a,
                    filename="a.pdf",
                    storage_key=f"{doc_a_id}.pdf",
                    sha256="a" * 64,
                    title="Paper A",
                    page_count=2,
                    file_size=100,
                    status="ready",
                    progress=100,
                )
            )
            session.add(
                Chunk(
                    id=parent_id,
                    document_id=doc_a_id,
                    user_id=user_a,
                    parent_id=None,
                    chunk_index=0,
                    type="text",
                    page=1,
                    section="Intro",
                    text="Parent full context containing the best evidence.",
                    token_count=10,
                    bboxes=[],
                )
            )
            await session.flush()
            session.add_all(
                [
                    Chunk(
                        id=c1_id,
                        document_id=doc_a_id,
                        user_id=user_a,
                        parent_id=parent_id,
                        chunk_index=1,
                        type="text",
                        page=1,
                        section="Intro",
                        text="Ordinary passage.",
                        token_count=3,
                        bboxes=[],
                    ),
                    Chunk(
                        id=c2_id,
                        document_id=doc_a_id,
                        user_id=user_a,
                        parent_id=parent_id,
                        chunk_index=2,
                        type="text",
                        page=1,
                        section="Intro",
                        text="This is the BEST matching passage.",
                        token_count=6,
                        bboxes=[],
                    ),
                ]
            )
            await session.commit()

        store.seed(user_a, VectorHit(c1_id, doc_a_id, parent_id, "text", 1, "Intro", 0.9))
        store.seed(user_a, VectorHit(c2_id, doc_a_id, parent_id, "text", 1, "Intro", 0.7))

        # User B trying to search User A's document -> 404
        blocked = await client.post(
            "/api/v1/search",
            json={"query": "best", "document_ids": [str(doc_a_id)]},
            headers={CSRF_HEADER_NAME: csrf_b},
        )
        assert blocked.status_code == 404

        # User B searching globally never sees User A's chunks
        empty_b = await client.post(
            "/api/v1/search",
            json={"query": "best"},
            headers={CSRF_HEADER_NAME: csrf_b},
        )
        assert empty_b.status_code == 200
        assert empty_b.json()["reranked"] == []
        assert user_b in store.queried_user_ids

        # Sign back in as User A -> sees all 4 stages with "BEST" reranked first!
        la = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "StrongPassword123!"},
        )
        csrf_a = str(la.json()["csrf_token"])
        res_a = await client.post(
            "/api/v1/search",
            json={"query": "best", "document_ids": [str(doc_a_id)]},
            headers={CSRF_HEADER_NAME: csrf_a},
        )
        assert res_a.status_code == 200
        body = res_a.json()
        assert len(body["dense"]) == 2
        assert len(body["sparse"]) == 2
        assert len(body["fused"]) == 2
        assert body["reranked"][0]["chunk_id"] == str(c2_id)
        assert body["reranked"][0]["parent_text"].startswith("Parent full context")

    await engine.dispose()
