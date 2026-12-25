"""Hybrid search and Retrieval Inspector endpoint (/api/v1/search)."""

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user, get_owned_document, require_csrf
from app.db.models import User
from app.db.session import get_db_session
from app.retrieval.hybrid import HybridRetriever, RetrievalResultItem
from app.schemas.search import SearchHitResponse, SearchRequest, SearchResponse

router = APIRouter(tags=["search"])


def _to_hit_response(item: RetrievalResultItem) -> SearchHitResponse:
    return SearchHitResponse(
        chunk_id=item.chunk_id,
        parent_id=item.parent_id,
        document_id=item.document_id,
        document_title=item.document_title,
        type=item.type,
        page=item.page,
        section=item.section,
        snippet=item.snippet,
        parent_text=item.parent_text,
        bboxes=item.bboxes,
        score=item.score,
        dense_rank=item.dense_rank,
        sparse_rank=item.sparse_rank,
    )


@router.post("/search", response_model=SearchResponse, dependencies=[Depends(require_csrf)])
async def search_papers(
    payload: SearchRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SearchResponse:
    """Return dense, sparse (keyword), fused (RRF), and reranked results side by side."""
    # Verify ownership of every requested document ID before hitting vector search.
    verified_doc_ids = []
    for doc_id in payload.document_ids:
        doc = await get_owned_document(session, current_user.id, doc_id)
        verified_doc_ids.append(doc.id)

    retriever: HybridRetriever = request.app.state.retriever
    output = await retriever.search(
        session,
        user_id=current_user.id,
        query=payload.query,
        document_ids=verified_doc_ids or None,
        preferred_type=payload.preferred_type,
        ensure_coverage=payload.comparison,
        top_k=payload.top_k,
    )
    return SearchResponse(
        query=output.query,
        dense=[_to_hit_response(item) for item in output.dense],
        sparse=[_to_hit_response(item) for item in output.sparse],
        fused=[_to_hit_response(item) for item in output.fused],
        reranked=[_to_hit_response(item) for item in output.reranked],
    )
