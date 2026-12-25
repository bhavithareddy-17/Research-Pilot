"""Phase 1 ML service entry point (full models wired in Phase 4)."""

import os
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ResearchPilot ML Service", version="0.1.0")


class MLHealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "ml"
    embed_model: str
    sparse_model: str
    reranker_model: str
    verifier_model: str
    models_loaded: bool


@app.get("/health", response_model=MLHealthResponse)
async def health() -> MLHealthResponse:
    return MLHealthResponse(
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-m3"),
        sparse_model=os.getenv("SPARSE_MODEL", "Qdrant/bm25"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        verifier_model=os.getenv("VERIFIER_MODEL", "cross-encoder/nli-deberta-v3-base"),
        models_loaded=False,
    )


@app.get("/ready", response_model=MLHealthResponse)
async def ready() -> MLHealthResponse:
    return await health()
