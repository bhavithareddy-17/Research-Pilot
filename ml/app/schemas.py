"""Pydantic v2 request and response schemas for the ML inference service."""

from typing import Literal

from pydantic import BaseModel, Field


class MLHealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "ml"
    embed_model: str
    sparse_model: str
    reranker_model: str
    verifier_model: str
    models_loaded: dict[str, bool]


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=128)


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbedItem(BaseModel):
    dense: list[float]
    sparse: SparseVector


class EmbedResponse(BaseModel):
    items: list[EmbedItem]
    dense_dim: int
    embed_model: str
    sparse_model: str


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=100)


class RerankResult(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    results: list[RerankResult]
    reranker_model: str


class VerifyPair(BaseModel):
    premise: str
    hypothesis: str


class VerifyRequest(BaseModel):
    pairs: list[VerifyPair] = Field(min_length=1, max_length=128)


class VerifyResult(BaseModel):
    entailment: float
    neutral: float
    contradiction: float
    label: Literal["entailment", "neutral", "contradiction"]


class VerifyResponse(BaseModel):
    results: list[VerifyResult]
    verifier_model: str
    label_map: dict[int, str]
