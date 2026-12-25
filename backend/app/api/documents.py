"""Document upload, list, detail, file download, and delete routes (/api/v1/documents)."""

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import (
    enforce_rate_limit,
    get_current_user,
    get_owned_document,
    require_csrf,
)
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.models import Document, User
from app.db.session import get_db_session
from app.ingestion.pipeline import JobQueue, VectorStore
from app.ingestion.storage import (
    delete_document_files,
    generate_storage_key,
    resolve_storage_path,
    sanitize_filename,
    save_pdf_bytes,
)
from app.ingestion.validator import validate_pdf_bytes, validate_pdf_extension
from app.schemas.documents import DocumentListResponse, DocumentResponse

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_SIZE = 1024 * 1024  # 1 MB streamed read chunks


def _to_response(doc: Document, *, deduplicated: bool = False) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        sha256=doc.sha256,
        title=doc.title,
        page_count=doc.page_count,
        file_size=doc.file_size,
        status=doc.status,
        progress=doc.progress,
        error=doc.error,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        deduplicated=deduplicated,
    )


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream upload bytes with a hard ceiling to avoid unbounded memory usage."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise AppError(
                code="file_too_large",
                message=f"PDF exceeds the {max_mb} MB upload limit.",
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _enforce_daily_upload_limit(session: AsyncSession, user_id: uuid.UUID) -> None:
    settings = get_settings()
    start_of_day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    count_result = await session.execute(
        select(func.count(Document.id)).where(
            Document.user_id == user_id,
            Document.created_at >= start_of_day,
        )
    )
    used_today = int(count_result.scalar_one() or 0)
    if used_today >= settings.daily_upload_limit_per_user:
        raise AppError(
            code="daily_upload_limit_exceeded",
            message=(
                f"Daily upload limit ({settings.daily_upload_limit_per_user} PDFs) reached. "
                "Please try again tomorrow."
            ),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    q: str | None = Query(default=None, max_length=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentListResponse:
    """List documents owned by the authenticated user with optional search."""
    stmt = select(Document).where(Document.user_id == current_user.id)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(Document.filename.ilike(pattern), Document.title.ilike(pattern))
        )
    stmt = stmt.order_by(Document.created_at.desc())
    rows = (await session.execute(stmt)).scalars().all()
    return DocumentListResponse(items=[_to_response(doc) for doc in rows], total=len(rows))


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_csrf)],
)
async def upload_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentResponse:
    """Validate, deduplicate by (user_id, sha256), store, and enqueue a PDF for ingestion."""
    settings = get_settings()
    await enforce_rate_limit(
        request,
        scope="upload",
        identifier=str(current_user.id),
        limit=settings.upload_rate_limit_per_minute,
        window_seconds=60,
    )

    raw_filename = file.filename or ""
    validate_pdf_extension(raw_filename)
    safe_name = sanitize_filename(raw_filename)

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    data = await _read_upload_limited(file, max_bytes=max_bytes)
    validated = validate_pdf_bytes(
        data,
        max_size_bytes=max_bytes,
        max_pages=settings.max_pdf_pages,
    )

    # Deduplicate per user by SHA-256 before checking daily quota or saving bytes.
    existing_result = await session.execute(
        select(Document).where(
            Document.user_id == current_user.id,
            Document.sha256 == validated.sha256,
        )
    )
    existing = existing_result.scalar_one_or_none()
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        return _to_response(existing, deduplicated=True)

    await _enforce_daily_upload_limit(session, current_user.id)

    storage_key = generate_storage_key()
    save_pdf_bytes(storage_key, data)

    doc = Document(
        user_id=current_user.id,
        filename=safe_name,
        storage_key=storage_key,
        sha256=validated.sha256,
        title=validated.title,
        page_count=validated.page_count,
        file_size=validated.file_size,
        status="queued",
        progress=0,
    )
    session.add(doc)
    try:
        await session.commit()
        await session.refresh(doc)
    except Exception:
        await session.rollback()
        delete_document_files(storage_key)
        raise

    job_queue: JobQueue = request.app.state.job_queue
    await job_queue.enqueue_ingestion(document_id=doc.id, user_id=current_user.id)
    return _to_response(doc)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentResponse:
    """Fetch a single document owned by the current user."""
    doc = await get_owned_document(session, current_user.id, document_id)
    return _to_response(doc)


@router.get("/{document_id}/file")
async def get_document_file(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    """Serve the PDF file for a document owned by the current user (supports Range requests)."""
    doc = await get_owned_document(session, current_user.id, document_id)
    try:
        pdf_path = resolve_storage_path(doc.storage_key)
    except ValueError as exc:
        raise AppError(
            code="document_file_missing",
            message="Document file is unavailable.",
            status_code=status.HTTP_404_NOT_FOUND,
        ) from exc
    if not pdf_path.exists():
        raise AppError(
            code="document_file_missing",
            message="Document file is unavailable.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{doc.filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_csrf)],
)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    """Delete a document, its DB chunks, Qdrant vectors, stored files, and queued job."""
    doc = await get_owned_document(session, current_user.id, document_id)
    storage_key = doc.storage_key

    job_queue: JobQueue = request.app.state.job_queue
    vector_store: VectorStore = request.app.state.vector_store

    await job_queue.cancel_ingestion(document_id=doc.id)
    await vector_store.delete_document(user_id=current_user.id, document_id=doc.id)
    await session.delete(doc)
    await session.commit()
    delete_document_files(storage_key)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
