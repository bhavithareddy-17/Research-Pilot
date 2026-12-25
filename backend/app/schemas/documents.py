"""Document API request and response schemas."""

import uuid
from datetime import datetime

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    sha256: str
    title: str | None
    page_count: int
    file_size: int
    status: str
    progress: int
    error: str | None
    created_at: datetime
    updated_at: datetime
    deduplicated: bool = False


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
