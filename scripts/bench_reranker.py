"""Benchmark rerankers on the target server (latency, RSS delta, and ordering).

Usage (run inside the ML container or an environment with sentence-transformers + psutil):
    python scripts/bench_reranker.py \
        --models cross-encoder/ms-marco-MiniLM-L-6-v2 BAAI/bge-reranker-v2-m3 \
        --runs 5
"""

import argparse
import gc
import json
import statistics
import time

DEFAULT_QUERY = "How does reciprocal rank fusion combine dense and sparse retrieval?"
DEFAULT_DOCS = [
    "Reciprocal Rank Fusion combines ranked lists using 1 / (k + rank) with k=60.",
    "Transformers use multi-head self-attention to model long-range sequence dependencies.",
    "Hybrid retrieval merges semantic vector search with BM25 lexical matching before reranking.",
    "Dropout regularizes neural networks by randomly zeroing activations during training.",
    "Cross-encoders jointly attend over query and passage tokens for higher ranking precision.",
    "PostgreSQL uses MVCC to isolate concurrent read and write transactions cleanly.",
    "Table headers should be repeated when splitting long tables across context chunks.",
    "Quantization reduces weight precision from FP32 to INT8 to lower CPU memory usage.",
] * 3  # 24 candidate passages (typical top-20 rerank batch)


def _rss_mb() -> float:
    import psutil

    return float(psutil.Process().memory_info().rss) / (1024 * 1024)


def benchmark_model(model_name: str, query: str, docs: list[str], runs: int) -> dict[str, object]:
    from sentence_transformers import CrossEncoder

    gc.collect()
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    model = CrossEncoder(model_name, device="cpu")
    load_seconds = time.perf_counter() - t0
    rss_after = _rss_mb()

    pairs = [[query, doc] for doc in docs]
    # Warm-up
    _ = model.predict(pairs, show_progress_bar=False)

    latencies_ms: list[float] = []
    last_scores: list[float] = []
    for _ in range(runs):
        ts = time.perf_counter()
        raw_scores = model.predict(pairs, show_progress_bar=False)
        latencies_ms.append((time.perf_counter() - ts) * 1000)
        last_scores = [float(s) for s in raw_scores]

    top_idx = sorted(range(len(last_scores)), key=lambda i: last_scores[i], reverse=True)[:3]
    del model
    gc.collect()

    return {
        "model": model_name,
        "candidates": len(docs),
        "load_seconds": round(load_seconds, 2),
        "rss_delta_mb": round(rss_after - rss_before, 1),
        "p50_ms": round(statistics.median(latencies_ms), 1),
        "max_ms": round(max(latencies_ms), 1),
        "top3_indices": top_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU rerankers for ResearchPilot")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-v2-m3"],
    )
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    results = [
        benchmark_model(name, DEFAULT_QUERY, DEFAULT_DOCS[:20], args.runs) for name in args.models
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
