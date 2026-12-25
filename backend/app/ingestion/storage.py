"""Safe filesystem storage helpers for uploaded PDFs and extracted figure assets."""

import os
import re
import shutil
import uuid
from pathlib import Path

from app.core.config import get_settings

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = os.path.basename(filename).strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        return "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:255]


def generate_storage_key() -> str:
    """Generate a collision-free storage key unrelated to the user's filename."""
    return f"{uuid.uuid4().hex}.pdf"


def _upload_root(upload_dir: str | None = None) -> Path:
    root = Path(upload_dir or get_settings().upload_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_storage_path(storage_key: str, upload_dir: str | None = None) -> Path:
    """Resolve a storage key strictly inside the configured upload root."""
    if not storage_key or "/" in storage_key or "\\" in storage_key or ".." in storage_key:
        raise ValueError("Invalid storage key")
    root = _upload_root(upload_dir)
    path = (root / storage_key).resolve()
    if path.parent != root:
        raise ValueError("Storage path escapes upload root")
    return path


def save_pdf_bytes(storage_key: str, data: bytes, upload_dir: str | None = None) -> Path:
    """Atomically persist PDF bytes to the upload directory."""
    dest = resolve_storage_path(storage_key, upload_dir)
    tmp_dest = dest.with_suffix(".pdf.tmp")
    tmp_dest.write_bytes(data)
    tmp_dest.replace(dest)
    return dest


def delete_document_files(storage_key: str, upload_dir: str | None = None) -> None:
    """Delete the stored PDF and any extracted figure directory for a document."""
    try:
        pdf_path = resolve_storage_path(storage_key, upload_dir)
    except ValueError:
        return
    if pdf_path.exists():
        pdf_path.unlink(missing_ok=True)
    stem = pdf_path.stem
    fig_dir = pdf_path.parent / "figures" / stem
    if fig_dir.exists() and fig_dir.is_dir():
        shutil.rmtree(fig_dir, ignore_errors=True)
