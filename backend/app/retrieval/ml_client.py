"""Async HTTP client talking to the shared ML service (/embed, /rerank, /verify)."""

from dataclasses import dataclass
from typing import Protocol

import httpx

from app.core.config import get_settings


@dataclass(frozen=True, slots=True)
class RerankItem:
    index: int
    score: float


@dataclass(frozen=True, slots=True)
class NLIVerification:
    entailment: float
    neutral: float
    contradiction: float
    label: str


class MLClient(Protocol):
    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]: ...

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankItem]: ...

    async def verify_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIVerification]: ...


class MLServiceClient:
    """Production httpx client implementing EmbeddingBackend and MLClient."""

    def __init__(self, base_url: str | None = None, timeout_seconds: float | None = None) -> None:
        settings = get_settings()
        self._base_url = (base_url or settings.ml_service_url).rstrip("/")
        self._timeout = timeout_seconds or settings.ml_timeout_seconds

    async def embed_texts(
        self, texts: list[str]
    ) -> list[tuple[list[float], list[int], list[float]]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/embed", json={"texts": texts})
            resp.raise_for_status()
            data = resp.json()
        return [
            (
                [float(v) for v in item["dense"]],
                [int(i) for i in item["sparse"]["indices"]],
                [float(v) for v in item["sparse"]["values"]],
            )
            for item in data["items"]
        ]

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankItem]:
        if not documents:
            return []
        payload: dict[str, object] = {"query": query, "documents": documents}
        if top_k is not None:
            payload["top_k"] = top_k
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/rerank", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return [
            RerankItem(index=int(r["index"]), score=float(r["score"]))
            for r in data["results"]
        ]

    async def verify_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIVerification]:
        if not pairs:
            return []
        payload = {"pairs": [{"premise": p, "hypothesis": h} for p, h in pairs]}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/verify", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return [
            NLIVerification(
                entailment=float(r["entailment"]),
                neutral=float(r["neutral"]),
                contradiction=float(r["contradiction"]),
                label=str(r["label"]),
            )
            for r in data["results"]
        ]
