"""Phase 4 ML service contract and NLI label-order tests."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.models import resolve_nli_label_map
from app.schemas import EmbedItem, RerankResult, SparseVector, VerifyPair, VerifyResult


class _FakeBackend:
    embed_model_name = "BAAI/bge-m3"
    sparse_model_name = "Qdrant/bm25"
    reranker_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    verifier_model_name = "cross-encoder/nli-deberta-v3-base"

    def loaded_status(self) -> dict[str, bool]:
        return {"embed": True, "sparse": True, "reranker": True, "verifier": True}

    def preload_all(self) -> None:
        return None

    def embed(self, texts: list[str]) -> list[EmbedItem]:
        return [
            EmbedItem(
                dense=[float(i + 1), 0.5, 0.25],
                sparse=SparseVector(indices=[1, 7], values=[0.8, 0.4]),
            )
            for i, _ in enumerate(texts)
        ]

    def rerank(self, query: str, documents: list[str], top_k: int | None) -> list[RerankResult]:
        ranked = [
            RerankResult(index=i, score=1.0 if "match" in d else 0.1)
            for i, d in enumerate(documents)
        ]
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_k] if top_k else ranked

    def verify(self, pairs: list[VerifyPair]) -> tuple[list[VerifyResult], dict[int, str]]:
        results = [
            VerifyResult(entailment=0.92, neutral=0.06, contradiction=0.02, label="entailment")
            for _ in pairs
        ]
        return results, {0: "contradiction", 1: "entailment", 2: "neutral"}


def test_resolve_nli_label_map_dynamic_orders() -> None:
    # Standard cross-encoder/nli-deberta-v3-base order
    assert resolve_nli_label_map({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        0: "contradiction",
        1: "entailment",
        2: "neutral",
    }
    # Reordered / uppercase / string keys must map dynamically
    assert resolve_nli_label_map({"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}) == {
        0: "entailment",
        1: "neutral",
        2: "contradiction",
    }
    # Missing label fails fast
    with pytest.raises(ValueError, match="missing required labels"):
        resolve_nli_label_map({0: "entailment", 1: "neutral"})


@pytest.mark.asyncio
async def test_ml_endpoints_embed_rerank_verify() -> None:
    app = create_app(backend=_FakeBackend())
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["models_loaded"]["embed"] is True

        e = await client.post("/embed", json={"texts": ["hello world", "second chunk"]})
        assert e.status_code == 200
        eb = e.json()
        assert eb["dense_dim"] == 3
        assert len(eb["items"]) == 2
        assert eb["items"][0]["sparse"]["indices"] == [1, 7]

        r = await client.post(
            "/rerank",
            json={"query": "q", "documents": ["nope", "exact match here"], "top_k": 1},
        )
        assert r.status_code == 200
        assert r.json()["results"][0]["index"] == 1

        v = await client.post(
            "/verify",
            json={"pairs": [{"premise": "A is true.", "hypothesis": "A holds."}]},
        )
        assert v.status_code == 200
        vb = v.json()
        assert vb["results"][0]["label"] == "entailment"
        assert vb["label_map"] == {"0": "contradiction", "1": "entailment", "2": "neutral"}
