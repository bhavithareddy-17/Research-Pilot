"""Rebuild Qdrant vector collection strictly from PostgreSQL (source of truth).

Usage inside the API container (or locally with env vars set):
    python deploy/rebuild_vectors.py --batch-size 32 --recreate
"""

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.models import Chunk  # noqa: E402
from app.db.session import dispose_engine, get_session_factory  # noqa: E402
from app.ingestion.pipeline import EmbeddedChunk  # noqa: E402
from app.retrieval.ml_client import MLServiceClient  # noqa: E402
from app.retrieval.qdrant_store import QdrantVectorStore  # noqa: E402


async def rebuild(*, batch_size: int, recreate: bool) -> None:
    settings = get_settings()
    store = QdrantVectorStore()
    ml = MLServiceClient()

    if recreate:
        client = store._get_client()
        if await client.collection_exists(settings.qdrant_collection):
            await client.delete_collection(settings.qdrant_collection)
            store._collection_ready = False
            print(f"Deleted existing collection '{settings.qdrant_collection}'.")

    await store.ensure_collection()

    factory = get_session_factory()
    async with factory() as session:
        rows = (
            await session.execute(
                select(Chunk)
                .where(Chunk.parent_id.is_not(None))
                .order_by(Chunk.document_id, Chunk.chunk_index)
            )
        ).scalars().all()

    total = len(rows)
    print(f"Rebuilding {total} child chunks into Qdrant '{settings.qdrant_collection}'...")

    for i in range(0, total, batch_size):
        batch = rows[i : i + batch_size]
        vectors = await ml.embed_texts([chunk.text for chunk in batch])
        items = [
            EmbeddedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                parent_id=chunk.parent_id,
                user_id=chunk.user_id,
                type=chunk.type,
                page=chunk.page,
                section=chunk.section,
                dense=vec[0],
                sparse_indices=vec[1],
                sparse_values=vec[2],
            )
            for chunk, vec in zip(batch, vectors, strict=True)
        ]
        await store.upsert_chunks(items)
        print(f"  Indexed {min(i + batch_size, total)}/{total}")

    await dispose_engine()
    print("Qdrant rebuild complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Qdrant vectors from PostgreSQL")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection")
    args = parser.parse_args()
    asyncio.run(rebuild(batch_size=args.batch_size, recreate=args.recreate))


if __name__ == "__main__":
    main()
