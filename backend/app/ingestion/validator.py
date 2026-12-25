"""PDF validation: extension, magic bytes, size, page count, encryption, scanned check."""

import hashlib
from dataclasses import dataclass

import pymupdf
from fastapi import status

from app.core.errors import AppError

PDF_MAGIC = b"%PDF-"
MIN_TEXT_CHARS_PER_PAGE = 25
MIN_TOTAL_TEXT_CHARS = 50


@dataclass(frozen=True, slots=True)
class ValidatedPDF:
    sha256: str
    file_size: int
    page_count: int
    title: str | None


def validate_pdf_extension(filename: str) -> None:
    if not filename or not filename.lower().endswith(".pdf"):
        raise AppError(
            code="invalid_file_extension",
            message="Only .pdf files are supported.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def validate_pdf_bytes(
    data: bytes,
    *,
    max_size_bytes: int,
    max_pages: int,
) -> ValidatedPDF:
    """Validate uploaded PDF bytes and reject invalid, oversized, encrypted, or scanned PDFs."""
    file_size = len(data)
    if file_size == 0:
        raise AppError(
            code="empty_file",
            message="Uploaded file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if file_size > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise AppError(
            code="file_too_large",
            message=f"PDF exceeds the {max_mb} MB upload limit.",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )
    if not data.startswith(PDF_MAGIC):
        raise AppError(
            code="invalid_pdf_signature",
            message="File does not appear to be a valid PDF document.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise AppError(
            code="corrupt_pdf",
            message="Could not read PDF file. It may be corrupted.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc

    try:
        if doc.needs_pass:
            raise AppError(
                code="encrypted_pdf",
                message="Password-protected PDFs are not supported.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        page_count = int(doc.page_count)
        if page_count < 1:
            raise AppError(
                code="empty_pdf",
                message="PDF contains no pages.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if page_count > max_pages:
            raise AppError(
                code="too_many_pages",
                message=f"PDF has {page_count} pages; the maximum allowed is {max_pages}.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        # Sample text across pages to detect scanned/image-only PDFs early.
        sample_indices = list(range(min(page_count, 5)))
        total_chars = 0
        for idx in sample_indices:
            text = doc[idx].get_text("text") or ""
            total_chars += len("".join(text.split()))
        avg_chars = total_chars / max(len(sample_indices), 1)
        if total_chars < MIN_TOTAL_TEXT_CHARS and avg_chars < MIN_TEXT_CHARS_PER_PAGE:
            raise AppError(
                code="scanned_pdf_not_supported",
                message=(
                    "This PDF appears to be scanned or image-only with no extractable text. "
                    "Please upload a text-based PDF."
                ),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )

        metadata = doc.metadata or {}
        raw_title = str(metadata.get("title") or "").strip()
        title = raw_title[:512] if raw_title else None
    finally:
        doc.close()

    sha256 = hashlib.sha256(data).hexdigest()
    return ValidatedPDF(
        sha256=sha256,
        file_size=file_size,
        page_count=page_count,
        title=title,
    )
