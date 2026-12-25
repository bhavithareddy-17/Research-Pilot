"""Shared ML inference service exposing /embed, /rerank, /verify, /health, and /ready."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.models import LocalMLBackend, MLBackend
from app.schemas import (
    EmbedRequest,
    EmbedResponse,
    MLHealthResponse,
    RerankRequest,
    RerankResponse,
    VerifyRequest,
    VerifyResponse,
)

logger = structlog.get_logger(__name__)


def create_app(backend: MLBackend | None = None) -> FastAPI:
    ml_backend: MLBackend = backend or LocalMLBackend()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if os.getenv("ML_PRELOAD_MODELS", "false").lower() == "true":
            logger.info("ml_preloading_models")
            ml_backend.preload_all()
            logger.info("ml_models_loaded", status=ml_backend.loaded_status())
        yield

    app = FastAPI(title="ResearchPilot ML Service", version="0.2.0", lifespan=lifespan)
    app.state.backend = ml_backend

    @app.get("/health", response_model=MLHealthResponse)
    async def health() -> MLHealthResponse:
        return MLHealthResponse(
            embed_model=ml_backend.embed_model_name,
            sparse_model=ml_backend.sparse_model_name,
            reranker_model=ml_backend.reranker_model_name,
            verifier_model=ml_backend.verifier_model_name,
            models_loaded=ml_backend.loaded_status(),
        )

    @app.get("/ready", response_model=MLHealthResponse)
    async def ready() -> MLHealthResponse:
        return await health()

    @app.post("/embed", response_model=EmbedResponse)
    async def embed(payload: EmbedRequest) -> EmbedResponse:
        items = ml_backend.embed(payload.texts)
        dense_dim = len(items[0].dense) if items else 0
        return EmbedResponse(
            items=items,
            dense_dim=dense_dim,
            embed_model=ml_backend.embed_model_name,
            sparse_model=ml_backend.sparse_model_name,
        )

    @app.post("/rerank", response_model=RerankResponse)
    async def rerank(payload: RerankRequest) -> RerankResponse:
        results = ml_backend.rerank(payload.query, payload.documents, payload.top_k)
        return RerankResponse(
            results=results,
            reranker_model=ml_backend.reranker_model_name,
        )

    @app.post("/verify", response_model=VerifyResponse)
    async def verify(payload: VerifyRequest) -> VerifyResponse:
        results, label_map = ml_backend.verify(payload.pairs)
        return VerifyResponse(
            results=results,
            verifier_model=ml_backend.verifier_model_name,
            label_map=label_map,
        )

    return app


app = create_app()
