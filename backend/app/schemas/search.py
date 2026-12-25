"""Search & Retrieval Inspector API schemas."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[uuid.UUID] = Field(default_factory=list)
    preferred_type: Literal["text", "table", "figure"] | None = None
    comparison: bool = False
    top_k: int = Field(default=8, ge=1, le=20)


class SearchHitResponse(BaseModel):
    chunk_id: uuid.UUID
    parent_id: uuid.UUID | None
    document_id: uuid.UUID
    document_title: str
    type: str
    page: int
    section: str | None
    snippet: str
    parent_text: str
    bboxes: list[dict[str, Any]]
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class SearchResponse(BaseModel):
    query: str
    dense: list[SearchHitResponse]
    sparse: list[SearchHitResponse]
    fused: list[SearchHitResponse]
    reranked: list[SearchHitResponse]
