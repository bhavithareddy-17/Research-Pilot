"""Qdrant vector store enforcing mandatory user_id filtering on every query and delete."""

import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.core.config import get_settings
from app.ingestion.pipeline import EmbeddedChunk

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DEFAULT_DENSE_DIM = 1024  # BAAI/bge-m3


@dataclass(frozen=True, slots=True)
class VectorHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    parent_id: uuid.UUID | None
    type: str
    page: int
    section: str | None
    score: float


def build_user_filter(
    *,
    user_id: uuid.UUID,
    document_ids: list[uuid.UUID] | None = None,
    chunk_type: str | None = None,
) -> models.Filter:
    """Build a Qdrant filter that ALWAYS restricts results to user_id."""
    must: list[models.Condition] = [
        models.FieldCondition(
            key="user_id",
            match=models.MatchValue(value=str(user_id)),
        )
    ]
    if document_ids:
        must.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=[str(doc_id) for doc_id in document_ids]),
            )
        )
    if chunk_type:
        must.append(
            models.FieldCondition(
                key="type",
                match=models.MatchValue(value=chunk_type),
            )
        )
    return models.Filter(must=must)


def stable_point_id(chunk_id: uuid.UUID) -> str:
    """Deterministic Qdrant point ID from chunk_id so retries are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"rp:chunk:{chunk_id}"))


class QdrantVectorStore:
    """Async Qdrant repository storing named dense + sparse vectors per child chunk."""

    def __init__(
        self,
        *,
        url: str | None = None,
        collection_name: str | None = None,
        api_key: str | None = None,
        dense_dim: int = DEFAULT_DENSE_DIM,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        settings = get_settings()
        self._url = url or settings.qdrant_url
        self._collection = collection_name or settings.qdrant_collection
        self._api_key = api_key if api_key is not None else (settings.qdrant_api_key or None)
        self._dense_dim = dense_dim
        self._client = client
        self._collection_ready = False

    def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(url=self._url, api_key=self._api_key)
        return self._client

    async def ensure_collection(self) -> None:
        if self._collection_ready:
            return
        client = self._get_client()
        exists = await client.collection_exists(self._collection)
        if not exists:
            await client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self._dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=False)
                    )
                },
            )
            for field_name in ("user_id", "document_id", "type"):
                await client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        self._collection_ready = True

    async def upsert_chunks(self, items: list[EmbeddedChunk]) -> None:
        if not items:
            return
        await self.ensure_collection()
        client = self._get_client()
        points = [
            models.PointStruct(
                id=stable_point_id(item.chunk_id),
                vector={
                    DENSE_VECTOR_NAME: item.dense,
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=item.sparse_indices,
                        values=item.sparse_values,
                    ),
                },
                payload={
                    "chunk_id": str(item.chunk_id),
                    "document_id": str(item.document_id),
                    "parent_id": str(item.parent_id) if item.parent_id else None,
                    "user_id": str(item.user_id),
                    "type": item.type,
                    "page": item.page,
                    "section": item.section,
                },
            )
            for item in items
        ]
        await client.upsert(collection_name=self._collection, points=points, wait=True)

    async def delete_document(self, *, user_id: uuid.UUID, document_id: uuid.UUID) -> None:
        await self.ensure_collection()
        client = self._get_client()
        flt = build_user_filter(user_id=user_id, document_ids=[document_id])
        await client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=flt),
            wait=True,
        )

    @staticmethod
    def _point_to_hit(point: Any) -> VectorHit:
        payload = point.payload or {}
        raw_parent = payload.get("parent_id")
        return VectorHit(
            chunk_id=uuid.UUID(str(payload["chunk_id"])),
            document_id=uuid.UUID(str(payload["document_id"])),
            parent_id=uuid.UUID(str(raw_parent)) if raw_parent else None,
            type=str(payload.get("type", "text")),
            page=int(payload.get("page", 1)),
            section=str(payload["section"]) if payload.get("section") else None,
            score=float(point.score),
        )

    async def search_dense(
        self,
        *,
        user_id: uuid.UUID,
        vector: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]:
        await self.ensure_collection()
        client = self._get_client()
        flt = build_user_filter(user_id=user_id, document_ids=document_ids, chunk_type=chunk_type)
        result = await client.query_points(
            collection_name=self._collection,
            query=vector,
            using=DENSE_VECTOR_NAME,
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [self._point_to_hit(pt) for pt in result.points]

    async def search_sparse(
        self,
        *,
        user_id: uuid.UUID,
        indices: list[int],
        values: list[float],
        document_ids: list[uuid.UUID] | None = None,
        chunk_type: str | None = None,
        limit: int = 40,
    ) -> list[VectorHit]:
        if not indices:
            return []
        await self.ensure_collection()
        client = self._get_client()
        flt = build_user_filter(user_id=user_id, document_ids=document_ids, chunk_type=chunk_type)
        result = await client.query_points(
            collection_name=self._collection,
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE_VECTOR_NAME,
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [self._point_to_hit(pt) for pt in result.points]
