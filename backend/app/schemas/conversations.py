"""Conversation, message, claim, and citation API schemas."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=255)
    document_ids: list[uuid.UUID] = Field(default_factory=list)


class ConversationSummaryResponse(BaseModel):
    id: uuid.UUID
    title: str
    document_ids: list[uuid.UUID]
    created_at: datetime
    updated_at: datetime


class CitationResponse(BaseModel):
    citation_num: int
    chunk_id: uuid.UUID | None
    page: int
    snippet: str
    bboxes: list[dict[str, Any]]


class ClaimResponse(BaseModel):
    id: uuid.UUID
    claim_index: int
    text: str
    label: str
    score: float | None
    citations: list[CitationResponse]


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    question_type: str | None
    confidence: float | None
    revised: bool
    quota_exhausted: bool
    evidence: list[dict[str, Any]]
    latency_ms: int | None
    created_at: datetime
    claims: list[ClaimResponse] = Field(default_factory=list)


class ConversationDetailResponse(BaseModel):
    id: uuid.UUID
    title: str
    document_ids: list[uuid.UUID]
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse]


class ConversationListResponse(BaseModel):
    items: list[ConversationSummaryResponse]
    total: int


class AskMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    document_ids: list[uuid.UUID] | None = None
