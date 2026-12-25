"""Singleton model loader registry for embed (dense + BM25 sparse), rerank, and NLI verify."""

import math
import os
import threading
from typing import Any, Literal, Protocol

from app.schemas import EmbedItem, RerankResult, SparseVector, VerifyPair, VerifyResult

NLILabel = Literal["entailment", "neutral", "contradiction"]
_REQUIRED_NLI_LABELS: frozenset[str] = frozenset({"entailment", "neutral", "contradiction"})


def resolve_nli_label_map(id2label: dict[int | str, str]) -> dict[int, NLILabel]:
    """Read label order dynamically from model.config.id2label and validate all 3 NLI labels."""
    resolved: dict[int, NLILabel] = {}
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        normalized = raw_name.strip().lower()
        if "contradict" in normalized:
            resolved[idx] = "contradiction"
        elif "entail" in normalized:
            resolved[idx] = "entailment"
        elif "neutral" in normalized:
            resolved[idx] = "neutral"
        else:
            raise ValueError(f"Unrecognized NLI label {raw_name!r} at index {idx}")

    found = set(resolved.values())
    if found != _REQUIRED_NLI_LABELS:
        missing = sorted(_REQUIRED_NLI_LABELS - found)
        raise ValueError(f"NLI model id2label missing required labels: {missing}")
    return resolved


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


class MLBackend(Protocol):
    embed_model_name: str
    sparse_model_name: str
    reranker_model_name: str
    verifier_model_name: str

    def loaded_status(self) -> dict[str, bool]: ...

    def preload_all(self) -> None: ...

    def embed(self, texts: list[str]) -> list[EmbedItem]: ...

    def rerank(self, query: str, documents: list[str], top_k: int | None) -> list[RerankResult]: ...

    def verify(self, pairs: list[VerifyPair]) -> tuple[list[VerifyResult], dict[int, str]]: ...


class LocalMLBackend:
    """CPU-friendly singleton backend loading each Hugging Face / FastEmbed model once."""

    def __init__(
        self,
        *,
        embed_model_name: str | None = None,
        sparse_model_name: str | None = None,
        reranker_model_name: str | None = None,
        verifier_model_name: str | None = None,
    ) -> None:
        self.embed_model_name = embed_model_name or os.getenv("EMBED_MODEL", "BAAI/bge-m3")
        self.sparse_model_name = sparse_model_name or os.getenv("SPARSE_MODEL", "Qdrant/bm25")
        self.reranker_model_name = reranker_model_name or os.getenv(
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )
        self.verifier_model_name = verifier_model_name or os.getenv(
            "VERIFIER_MODEL",
            "cross-encoder/nli-deberta-v3-base",
        )

        self._lock = threading.Lock()
        self._embedder: Any = None
        self._sparse_embedder: Any = None
        self._reranker: Any = None
        self._nli_tokenizer: Any = None
        self._nli_model: Any = None
        self._nli_label_map: dict[int, NLILabel] | None = None

        self._configure_threads()

    @staticmethod
    def _configure_threads() -> None:
        raw_threads = os.getenv("OMP_NUM_THREADS", "2")
        try:
            threads = max(1, int(raw_threads))
        except ValueError:
            threads = 2
        try:
            import torch

            torch.set_num_threads(threads)
        except Exception:
            pass

    def loaded_status(self) -> dict[str, bool]:
        return {
            "embed": self._embedder is not None,
            "sparse": self._sparse_embedder is not None,
            "reranker": self._reranker is not None,
            "verifier": self._nli_model is not None,
        }

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    self._embedder = SentenceTransformer(self.embed_model_name, device="cpu")
        return self._embedder

    def _get_sparse_embedder(self) -> Any:
        if self._sparse_embedder is None:
            with self._lock:
                if self._sparse_embedder is None:
                    from fastembed import SparseTextEmbedding

                    self._sparse_embedder = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    from sentence_transformers import CrossEncoder

                    self._reranker = CrossEncoder(self.reranker_model_name, device="cpu")
        return self._reranker

    def _get_nli(self) -> tuple[Any, Any, dict[int, NLILabel]]:
        if self._nli_model is None or self._nli_tokenizer is None or self._nli_label_map is None:
            with self._lock:
                if (
                    self._nli_model is None
                    or self._nli_tokenizer is None
                    or self._nli_label_map is None
                ):
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(self.verifier_model_name)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        self.verifier_model_name
                    )
                    model.eval()
                    label_map = resolve_nli_label_map(model.config.id2label)
                    self._nli_tokenizer = tokenizer
                    self._nli_model = model
                    self._nli_label_map = label_map
        return self._nli_tokenizer, self._nli_model, self._nli_label_map

    def preload_all(self) -> None:
        self._get_embedder()
        self._get_sparse_embedder()
        self._get_reranker()
        self._get_nli()

    def embed(self, texts: list[str]) -> list[EmbedItem]:
        embedder = self._get_embedder()
        sparse_model = self._get_sparse_embedder()

        dense_matrix = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        sparse_outputs = list(sparse_model.embed(texts))

        items: list[EmbedItem] = []
        for dense_vec, sparse_vec in zip(dense_matrix, sparse_outputs, strict=True):
            items.append(
                EmbedItem(
                    dense=[float(v) for v in dense_vec],
                    sparse=SparseVector(
                        indices=[int(i) for i in sparse_vec.indices],
                        values=[float(v) for v in sparse_vec.values],
                    ),
                )
            )
        return items

    def rerank(self, query: str, documents: list[str], top_k: int | None) -> list[RerankResult]:
        reranker = self._get_reranker()
        pairs = [[query, doc] for doc in documents]
        scores = reranker.predict(pairs, show_progress_bar=False)
        ranked = [RerankResult(index=i, score=float(s)) for i, s in enumerate(scores)]
        ranked.sort(key=lambda r: r.score, reverse=True)
        if top_k is not None:
            return ranked[:top_k]
        return ranked

    def verify(self, pairs: list[VerifyPair]) -> tuple[list[VerifyResult], dict[int, str]]:
        import torch

        tokenizer, model, label_map = self._get_nli()
        premises = [p.premise for p in pairs]
        hypotheses = [p.hypothesis for p in pairs]

        encoded = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits_tensor = model(**encoded).logits

        results: list[VerifyResult] = []
        for row in logits_tensor.tolist():
            probs = _softmax([float(v) for v in row])
            scores: dict[NLILabel, float] = {
                label_map[idx]: probs[idx] for idx in range(len(probs))
            }
            best_label = max(scores, key=lambda lbl: scores[lbl])
            results.append(
                VerifyResult(
                    entailment=round(scores["entailment"], 6),
                    neutral=round(scores["neutral"], 6),
                    contradiction=round(scores["contradiction"], 6),
                    label=best_label,
                )
            )
        return results, {int(k): str(v) for k, v in label_map.items()}
