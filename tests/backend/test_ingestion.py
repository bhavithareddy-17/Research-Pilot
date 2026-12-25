"""Phase 3 tests: PDF validation, parsing, chunking, figure cache, ingestion pipeline, API."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pymupdf
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.service import create_invite_code
from app.core.config import get_settings
from app.core.csrf import CSRF_HEADER_NAME
from app.core.rate_limit import InMemoryRateLimiter
from app.db.base import Base
from app.db.models import Chunk, Document, LLMCache
from app.db.session import get_db_session
from app.ingestion.chunker import _split_table_with_header, build_parent_child_chunks
from app.ingestion.parser import ParsedElement, parse_pdf
from app.ingestion.pipeline import EmbeddedChunk, InMemoryJobQueue, run_ingestion_pipeline
from app.ingestion.storage import resolve_storage_path
from app.main import create_app


def _make_text_pdf(*, extra_text: str = "", pages: int = 1) -> bytes:
    doc = pymupdf.open()
    for p in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), "1 Introduction", fontsize=18, fontname="hebo")
        body = (
            f"Page {p + 1}. Transformers rely on self-attention mechanisms to model long-range "
            "dependencies in sequences without recurrence or convolutions. "
            "This research paper demonstrates strong empirical accuracy on multiple benchmarks. "
            + extra_text
        )
        page.insert_textbox(pymupdf.Rect(72, 110, 520, 320), body, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return bytes(data)


def _make_scanned_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return bytes(data)


def _make_figure_and_table_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 60), "Results Overview", fontsize=16, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(72, 90, 520, 150),
        "Our proposed ResearchPilot architecture outperforms baseline systems on recall and "
        "verification faithfulness across all evaluated academic corpora.",
        fontsize=11,
    )
    # Draw a simple bordered table
    x0, y0, x1, y1 = 72, 170, 420, 260
    page.draw_rect(pymupdf.Rect(x0, y0, x1, y1))
    page.draw_line((x0, 200), (x1, 200))
    page.draw_line((x0, 230), (x1, 230))
    page.draw_line((240, y0), (240, y1))
    page.insert_text((82, 190), "Model", fontsize=10, fontname="hebo")
    page.insert_text((250, 190), "Recall@5", fontsize=10, fontname="hebo")
    page.insert_text((82, 220), "Baseline", fontsize=10)
    page.insert_text((250, 220), "0.71", fontsize=10)
    page.insert_text((82, 250), "Hybrid+RRF", fontsize=10)
    page.insert_text((250, 250), "0.89", fontsize=10)

    # Insert a figure >= 80x80 px + caption below
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 100), False)
    pix.clear_with(120)
    page.insert_image(pymupdf.Rect(72, 300, 252, 430), pixmap=pix)
    page.insert_text((72, 450), "Figure 1: Recall curve across retrieval stages.", fontsize=10)

    data = doc.tobytes()
    doc.close()
    return bytes(data)


class _FakeVectorStore:
    def __init__(self) -> None:
        self.upserted: list[EmbeddedChunk] = []
        self.deleted: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def upsert_chunks(self, items: list[EmbeddedChunk]) -> None:
        self.upserted.extend(items)

    async def delete_document(self, *, user_id: uuid.UUID, document_id: uuid.UUID) -> None:
        self.deleted.append((user_id, document_id))
        self.upserted = [
            item
            for item in self.upserted
            if not (item.user_id == user_id and item.document_id == document_id)
        ]


class _FakeEmbedder:
    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]:
        return [([0.1] * 4, [1, 2], [0.5, 0.3]) for _ in texts]


class _FakeFigureDescriber:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    async def describe(
        self,
        *,
        user_id: uuid.UUID,
        image_bytes: bytes,
        image_ext: str,
        caption: str | None,
    ) -> str | None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("quota exhausted")
        return "Bar chart showing hybrid retrieval outperforming baseline."


@pytest.fixture
async def doc_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[
    tuple[
        AsyncClient,
        async_sessionmaker[AsyncSession],
        InMemoryJobQueue,
        _FakeVectorStore,
        Path,
    ]
]:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    get_settings.cache_clear()

    db_path = tmp_path / "docs_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    job_queue = InMemoryJobQueue()
    vector_store = _FakeVectorStore()
    app = create_app(
        rate_limiter=InMemoryRateLimiter(),
        job_queue=job_queue,
        vector_store=vector_store,
    )

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost:8080") as client:
        yield client, factory, job_queue, vector_store, upload_dir

    await engine.dispose()
    get_settings.cache_clear()


async def _register(
    client: AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    email: str,
) -> tuple[uuid.UUID, str]:
    async with factory() as session:
        code, _ = await create_invite_code(session, label="test", max_uses=1)
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "invite_code": code},
    )
    assert resp.status_code == 201
    return uuid.UUID(resp.json()["user"]["id"]), str(resp.json()["csrf_token"])


def test_table_split_repeats_header() -> None:
    headers = ["Method", "Score", "Notes"]
    rows = [
        [f"Model_{i}", f"{i / 10:.2f}", "evaluation result benchmark detail"] for i in range(60)
    ]
    parts = _split_table_with_header(headers, rows, max_tokens=120)
    assert len(parts) > 1
    for part in parts:
        assert "| Method | Score | Notes |" in part


def test_chunker_builds_parent_child_with_overlap() -> None:
    long_text = " ".join(f"word{i}" for i in range(1100))
    elements = [
        ParsedElement(
            type="text",
            page=1,
            section="Method",
            text=long_text,
            bbox={"page": 1, "x0": 0, "y0": 0, "x1": 100, "y1": 100},
        )
    ]
    parents, children = build_parent_child_chunks(elements)
    assert len(parents) == 1
    assert len(children) >= 3
    # Confirm consecutive children overlap
    c0_words = set(children[0].text.split()[-60:])
    c1_words = set(children[1].text.split()[:60])
    assert len(c0_words.intersection(c1_words)) >= 30


def test_parser_extracts_text_table_figure_and_bboxes() -> None:
    pdf_bytes = _make_figure_and_table_pdf()
    parsed = parse_pdf(pdf_bytes, max_figures=10)
    assert parsed.page_count == 1
    types = {e.type for e in parsed.elements}
    assert "text" in types or "heading" in types
    assert "figure" in types
    fig = next(e for e in parsed.elements if e.type == "figure")
    assert fig.image_hash is not None
    assert fig.caption is not None and "Figure 1" in fig.caption
    assert fig.bbox["page"] == 1


@pytest.mark.asyncio
async def test_upload_dedupe_rejections_and_delete(
    doc_env: tuple[
        AsyncClient,
        async_sessionmaker[AsyncSession],
        InMemoryJobQueue,
        _FakeVectorStore,
        Path,
    ],
) -> None:
    client, factory, job_queue, vector_store, upload_dir = doc_env
    user_id, csrf = await _register(client, factory, "alice@example.com")
    headers = {CSRF_HEADER_NAME: csrf}

    # Wrong extension -> 400
    bad_ext = await client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        headers=headers,
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"]["code"] == "invalid_file_extension"

    # Bad PDF signature -> 400
    bad_sig = await client.post(
        "/api/v1/documents",
        files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
        headers=headers,
    )
    assert bad_sig.status_code == 400
    assert bad_sig.json()["error"]["code"] == "invalid_pdf_signature"

    # Scanned PDF rejected -> 422
    scanned = await client.post(
        "/api/v1/documents",
        files={"file": ("scan.pdf", _make_scanned_pdf(), "application/pdf")},
        headers=headers,
    )
    assert scanned.status_code == 422
    assert scanned.json()["error"]["code"] == "scanned_pdf_not_supported"

    # Valid PDF -> 202 queued
    pdf_bytes = _make_figure_and_table_pdf()
    up1 = await client.post(
        "/api/v1/documents",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up1.status_code == 202
    doc_data = up1.json()
    doc_id = uuid.UUID(doc_data["id"])
    assert doc_data["status"] == "queued"
    assert doc_data["deduplicated"] is False
    assert len(job_queue.enqueued) == 1

    # Uploading same sha256 returns existing document (200) without re-enqueueing
    up2 = await client.post(
        "/api/v1/documents",
        files={"file": ("paper_copy.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up2.status_code == 200
    assert up2.json()["id"] == str(doc_id)
    assert up2.json()["deduplicated"] is True
    assert len(job_queue.enqueued) == 1

    # Run ingestion pipeline with fake embedder, vector store, and figure describer
    describer = _FakeFigureDescriber()
    async with factory() as session:
        done = await run_ingestion_pipeline(
            session,
            document_id=doc_id,
            user_id=user_id,
            upload_dir=str(upload_dir),
            figure_describer=describer,
            embedder=_FakeEmbedder(),
            vector_store=vector_store,
        )
    assert done is not None
    assert done.status == "ready"
    assert done.progress == 100
    assert describer.calls == 1
    assert len(vector_store.upserted) > 0

    # Verify retry uses cached figure description (no second LLM call)
    async with factory() as session:
        done2 = await run_ingestion_pipeline(
            session,
            document_id=doc_id,
            user_id=user_id,
            upload_dir=str(upload_dir),
            figure_describer=describer,
            embedder=_FakeEmbedder(),
            vector_store=vector_store,
        )
    assert done2 is not None and done2.status == "ready"
    assert describer.calls == 1  # served from per-user LLMCache!

    async with factory() as session:
        cache_rows = (await session.execute(select(LLMCache))).scalars().all()
        assert len(cache_rows) == 1

    # Download file works for owner
    file_resp = await client.get(f"/api/v1/documents/{doc_id}/file")
    assert file_resp.status_code == 200
    assert file_resp.headers["content-type"] == "application/pdf"
    assert file_resp.headers["x-content-type-options"] == "nosniff"
    assert file_resp.content.startswith(b"%PDF-")

    # Cross-user isolation: User B cannot see, fetch file, or delete User A's doc
    _, csrf_b = await _register(client, factory, "bob@example.com")
    list_b = await client.get("/api/v1/documents")
    assert list_b.json()["total"] == 0
    assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404
    assert (await client.get(f"/api/v1/documents/{doc_id}/file")).status_code == 404
    assert (
        await client.delete(f"/api/v1/documents/{doc_id}", headers={CSRF_HEADER_NAME: csrf_b})
    ).status_code == 404

    # Log back in as Alice and delete -> removes DB rows, vectors, files, and cancels job
    await client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    async with factory() as session:
        storage_key = (await session.execute(select(Document.storage_key))).scalar_one()
    stored_path = resolve_storage_path(storage_key, str(upload_dir))
    assert stored_path.exists()

    login_alice = await client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "StrongPassword123!"},
    )
    alice_csrf = login_alice.json()["csrf_token"]
    del_resp = await client.delete(
        f"/api/v1/documents/{doc_id}",
        headers={CSRF_HEADER_NAME: alice_csrf},
    )
    assert del_resp.status_code == 204
    assert not stored_path.exists()
    assert doc_id in job_queue.cancelled
    assert any(d_id == doc_id for _, d_id in vector_store.deleted)
    async with factory() as session:
        assert (await session.execute(select(Chunk))).scalars().all() == []


@pytest.mark.asyncio
async def test_failed_ingestion_leaves_no_partial_data(
    doc_env: tuple[
        AsyncClient,
        async_sessionmaker[AsyncSession],
        InMemoryJobQueue,
        _FakeVectorStore,
        Path,
    ],
) -> None:
    client, factory, _, vector_store, upload_dir = doc_env
    user_id, csrf = await _register(client, factory, "charlie@example.com")

    up = await client.post(
        "/api/v1/documents",
        files={"file": ("doc.pdf", _make_text_pdf(), "application/pdf")},
        headers={CSRF_HEADER_NAME: csrf},
    )
    assert up.status_code == 202
    doc_id = uuid.UUID(up.json()["id"])

    class _ExplodingEmbedder:
        async def embed_texts(
            self, texts: list[str]
        ) -> list[tuple[list[float], list[int], list[float]]]:
            raise RuntimeError("ML service unavailable")

    async with factory() as session:
        res = await run_ingestion_pipeline(
            session,
            document_id=doc_id,
            user_id=user_id,
            upload_dir=str(upload_dir),
            embedder=_ExplodingEmbedder(),
            vector_store=vector_store,
        )
    assert res is not None
    assert res.status == "failed"
    assert res.error is not None and "ML service unavailable" in res.error
    assert vector_store.upserted == []
    async with factory() as session:
        assert (await session.execute(select(Chunk))).scalars().all() == []
