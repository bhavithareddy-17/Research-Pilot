"""Lightweight cloud-friendly stand-in for the local ML service (used only when LITE_MODE=true).

- Dense embeddings: Gemini `gemini-embedding-001` (768 dims, free tier: 100 RPM / 1,000 RPD)
- Sparse vectors: pure-Python hashed term-frequency vector stored persistently in Qdrant
- Reranking & claim verification: lightweight token-overlap scoring (fits 512 MB Render Free RAM)

Note: Full-stack mode (LITE_MODE=false, default) uses local BAAI/bge-m3 + FastEmbed BM25 +
cross-encoder reranker + cross-encoder/nli-deberta-v3-base via the dedicated `ml` service.
"""

import asyncio
import hashlib
import math
import re
import uuid
from collections import Counter
from typing import Any

import structlog

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ingestion.pipeline import EmbeddedChunk, run_ingestion_pipeline
from app.retrieval.ml_client import NLIVerification, RerankItem

logger = structlog.get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
        "was", "were", "be", "by", "as", "at", "with", "that", "this", "it", "from",
    }
)
LITE_DENSE_DIM = 768
_SPARSE_BUCKETS = 262_144


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOP_WORDS and len(w) > 1]


def _sparse_vector(text: str) -> tuple[list[int], list[float]]:
    counts = Counter(_tokens(text))
    if not counts:
        return [], []
    hashed: dict[int, float] = {}
    for tok, cnt in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "big") % _SPARSE_BUCKETS
        # Sublinear TF scaling approximates BM25 term saturation without a corpus index
        tf = 1.0 + math.log(cnt)
        hashed[idx] = hashed.get(idx, 0.0) + tf
    indices = sorted(hashed.keys())
    values = [round(hashed[i], 5) for i in indices]
    return indices, values


def _local_hash_dense(text: str, dim: int = LITE_DENSE_DIM) -> list[float]:
    """Deterministic fallback vector if GEMINI_API_KEY is unset."""
    vec = [0.0] * dim
    for tok in _tokens(text):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        vec[int.from_bytes(digest, "big") % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class LiteMLClient:
    """Zero-PyTorch MLClient using Gemini free-tier embeddings + lexical rerank/verify."""

    def __init__(self, *, api_key: str | None = None, model: str | None = None) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.gemini_api_key.strip()
        self._model = model or settings.gemini_embed_model
        self._client: Any = None

    def _get_client(self) -> Any:
        if not self._api_key:
            return None
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=30_000),
            )
        return self._client

    async def _gemini_embed_batch(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        if client is None:
            return [_local_hash_dense(t) for t in texts]

        from google.genai import types

        def _call() -> Any:
            return client.models.embed_content(
                model=self._model,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=LITE_DENSE_DIM),
            )

        resp = await asyncio.wait_for(asyncio.to_thread(_call), timeout=35.0)
        embeddings = getattr(resp, "embeddings", None) or []
        vectors: list[list[float]] = []
        for emb in embeddings:
            vals = [float(v) for v in (getattr(emb, "values", None) or [])]
            if len(vals) != LITE_DENSE_DIM:
                vectors.append(_local_hash_dense(""))
                continue
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            vectors.append([v / norm for v in vals])
        return vectors

    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]:
        if not texts:
            return []
        try:
            dense_vecs = await self._gemini_embed_batch(texts)
        except Exception as exc:
            logger.warning("lite_embed_fallback", exc_type=type(exc).__name__)
            dense_vecs = [_local_hash_dense(t) for t in texts]

        result: list[tuple[list[float], list[int], list[float]]] = []
        for text, dense in zip(texts, dense_vecs, strict=True):
            s_idx, s_val = _sparse_vector(text)
            result.append((dense, s_idx, s_val))
        return result

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankItem]:
        q_toks = set(_tokens(query))
        ranked: list[RerankItem] = []
        for i, doc in enumerate(documents):
            d_toks = _tokens(doc)
            if not q_toks or not d_toks:
                score = 0.0
            else:
                hits = sum(1 for t in d_toks if t in q_toks)
                unique_ratio = len(q_toks & set(d_toks)) / len(q_toks)
                score = unique_ratio + 0.1 * hits / math.sqrt(len(d_toks))
            ranked.append(RerankItem(index=i, score=round(score, 5)))
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_k] if top_k is not None else ranked

    async def verify_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIVerification]:
        """Lightweight lexical coverage check (stand-in for DeBERTa NLI in 512 MB Lite mode)."""
        out: list[NLIVerification] = []
        for premise, hypothesis in pairs:
            p_set = set(_tokens(premise))
            h_set = set(_tokens(hypothesis))
            if not h_set:
                out.append(
                    NLIVerification(entailment=0.0, neutral=1.0, contradiction=0.0, label="neutral")
                )
                continue
            overlap = len(p_set & h_set) / len(h_set)
            if overlap >= 0.45:
                score = min(0.95, round(0.55 + overlap * 0.4, 4))
                out.append(
                    NLIVerification(
                        entailment=score,
                        neutral=round(1.0 - score, 4),
                        contradiction=0.0,
                        label="entailment",
                    )
                )
            else:
                ent = round(overlap * 0.9, 4)
                out.append(
                    NLIVerification(
                        entailment=ent,
                        neutral=round(1.0 - ent, 4),
                        contradiction=0.0,
                        label="neutral",
                    )
                )
        return out


class InProcessJobQueue:
    """Runs PDF ingestion via asyncio.create_task when Redis/arq are unavailable (LITE_MODE)."""

    def __init__(self, *, embedder: LiteMLClient, vector_store: Any) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._tasks: dict[uuid.UUID, asyncio.Task[None]] = {}

    async def enqueue_ingestion(self, *, document_id: uuid.UUID, user_id: uuid.UUID) -> str:
        async def _run() -> None:
            factory = get_session_factory()
            async with factory() as session:
                await run_ingestion_pipeline(
                    session,
                    document_id=document_id,
                    user_id=user_id,
                    embedder=self._embedder,
                    vector_store=self._store,
                )

        task = asyncio.create_task(_run())
        self._tasks[document_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(document_id, None))
        return f"inproc:{document_id}"

    async def cancel_ingestion(self, *, document_id: uuid.UUID) -> None:
        task = self._tasks.pop(document_id, None)
        if task is not None and not task.done():
            task.cancel()


def unused_helper(_: EmbeddedChunk | None) -> None:
    return None
