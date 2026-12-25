"""Conversations and SSE question-answering routes (/api/v1/conversations)."""

import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.agents.pipeline import QAState, build_qa_graph
from app.auth.dependencies import (
    get_current_user,
    get_owned_conversation,
    get_owned_document,
    require_csrf,
)
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.models import Claim, Conversation, ConversationDocument, Message, User
from app.db.session import get_db_session
from app.llm.gemini import GeminiClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ml_client import MLClient
from app.schemas.conversations import (
    AskMessageRequest,
    CitationResponse,
    ClaimResponse,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    MessageResponse,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _message_to_response(msg: Message) -> MessageResponse:
    return MessageResponse(
        id=msg.id,
        role=msg.role,
        content=msg.content,
        question_type=msg.question_type,
        confidence=msg.confidence,
        revised=msg.revised,
        quota_exhausted=msg.quota_exhausted,
        evidence=list(msg.evidence or []),
        latency_ms=msg.latency_ms,
        created_at=msg.created_at,
        claims=[
            ClaimResponse(
                id=claim.id,
                claim_index=claim.claim_index,
                text=claim.text,
                label=claim.label,
                score=claim.score,
                citations=[
                    CitationResponse(
                        citation_num=cit.citation_num,
                        chunk_id=cit.chunk_id,
                        page=cit.page,
                        snippet=cit.snippet,
                        bboxes=list(cit.bboxes or []),
                    )
                    for cit in claim.citations
                ],
            )
            for claim in msg.claims
        ],
    )


async def _enforce_daily_question_limit(session: AsyncSession, user_id: uuid.UUID) -> None:
    settings = get_settings()
    start_of_day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    count_res = await session.execute(
        select(func.count(Message.id))
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Conversation.user_id == user_id,
            Message.role == "user",
            Message.created_at >= start_of_day,
        )
    )
    used = int(count_res.scalar_one() or 0)
    if used >= settings.daily_question_limit_per_user:
        raise AppError(
            code="daily_question_limit_exceeded",
            message=(
                f"Daily question limit ({settings.daily_question_limit_per_user}) reached. "
                "Please try again tomorrow."
            ),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationListResponse:
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == current_user.id)
        .options(selectinload(Conversation.document_links))
        .order_by(Conversation.updated_at.desc())
    )
    rows = (await session.execute(stmt)).scalars().all()
    items = [
        ConversationSummaryResponse(
            id=c.id,
            title=c.title,
            document_ids=[link.document_id for link in c.document_links],
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in rows
    ]
    return ConversationListResponse(items=items, total=len(items))


@router.post(
    "",
    response_model=ConversationSummaryResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_csrf)],
)
async def create_conversation(
    payload: ConversationCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationSummaryResponse:
    verified_ids: list[uuid.UUID] = []
    for doc_id in payload.document_ids:
        doc = await get_owned_document(session, current_user.id, doc_id)
        if doc.id not in verified_ids:
            verified_ids.append(doc.id)

    conv = Conversation(user_id=current_user.id, title=payload.title.strip())
    session.add(conv)
    await session.flush()
    for doc_id in verified_ids:
        session.add(ConversationDocument(conversation_id=conv.id, document_id=doc_id))
    await session.commit()
    await session.refresh(conv)
    return ConversationSummaryResponse(
        id=conv.id,
        title=conv.title,
        document_ids=verified_ids,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationDetailResponse:
    stmt = (
        select(Conversation)
        .where(Conversation.id == conversation_id, Conversation.user_id == current_user.id)
        .options(
            selectinload(Conversation.document_links),
            selectinload(Conversation.messages)
            .selectinload(Message.claims)
            .selectinload(Claim.citations),
        )
    )
    conv = (await session.execute(stmt)).scalar_one_or_none()
    if conv is None:
        raise AppError(
            code="conversation_not_found",
            message="Conversation not found.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return ConversationDetailResponse(
        id=conv.id,
        title=conv.title,
        document_ids=[link.document_id for link in conv.document_links],
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[_message_to_response(m) for m in conv.messages],
    )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_csrf)],
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    conv = await get_owned_conversation(session, current_user.id, conversation_id)
    await session.delete(conv)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{conversation_id}/messages", dependencies=[Depends(require_csrf)])
async def ask_message(
    conversation_id: uuid.UUID,
    payload: AskMessageRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    """Run the LangGraph QA pipeline and stream stage events + final verified answer over SSE."""
    conv = await get_owned_conversation(session, current_user.id, conversation_id)
    await _enforce_daily_question_limit(session, current_user.id)

    # Resolve target document IDs (override if supplied, else conversation links).
    if payload.document_ids is not None:
        doc_ids: list[uuid.UUID] = []
        for did in payload.document_ids:
            doc = await get_owned_document(session, current_user.id, did)
            if doc.id not in doc_ids:
                doc_ids.append(doc.id)
    else:
        link_rows = (
            await session.execute(
                select(ConversationDocument.document_id).where(
                    ConversationDocument.conversation_id == conv.id
                )
            )
        ).scalars().all()
        doc_ids = list(link_rows)

    # Load recent history before persisting the new user turn.
    hist_rows = (
        await session.execute(
            select(Message.role, Message.content)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.created_at.desc())
            .limit(6)
        )
    ).all()
    history = [(str(r), str(c)) for r, c in reversed(hist_rows)]

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=payload.content.strip(),
        revised=False,
        quota_exhausted=False,
        evidence=[],
    )
    session.add(user_msg)
    await session.commit()

    retriever: HybridRetriever = request.app.state.retriever
    ml_client: MLClient = request.app.state.ml_client
    gemini: GeminiClient = request.app.state.gemini_client

    async def event_stream() -> AsyncIterator[str]:
        import asyncio

        queue: asyncio.Queue[str] = asyncio.Queue()

        async def _emit(stage: str, data: dict[str, Any]) -> None:
            await queue.put(_sse_event("stage", {"stage": stage, **data}))

        graph = build_qa_graph(
            session=session,
            retriever=retriever,
            ml_client=ml_client,
            gemini=gemini,
            emit=_emit,
        )
        initial_state: QAState = {
            "user_id": current_user.id,
            "conversation_id": conv.id,
            "document_ids": doc_ids,
            "question": payload.content.strip(),
            "standalone_question": payload.content.strip(),
            "history": history,
            "gemini_calls": 0,
            "revised": False,
            "quota_exhausted": False,
            "started_at": time.perf_counter(),
        }

        task = asyncio.create_task(graph.ainvoke(initial_state))
        while not task.done():
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=0.05)
                yield msg
            except TimeoutError:
                continue

        while not queue.empty():
            yield queue.get_nowait()

        try:
            final_state: QAState = await task
        except Exception:
            yield _sse_event(
                "error",
                {"code": "pipeline_error", "message": "Failed to generate answer."},
            )
            return

        saved_id = final_state.get("saved_message_id")
        if saved_id is not None:
            saved_msg = (
                await session.execute(
                    select(Message)
                    .where(Message.id == saved_id)
                    .options(selectinload(Message.claims).selectinload(Claim.citations))
                )
            ).scalar_one()
            serialized = _message_to_response(saved_msg).model_dump(mode="json")
            if final_state.get("quota_exhausted"):
                yield _sse_event(
                    "quota_exhausted",
                    {
                        "message": final_state.get("quota_message"),
                        "retry_after_seconds": final_state.get("retry_after_seconds"),
                        "answer": serialized,
                    },
                )
            else:
                yield _sse_event("answer", serialized)
        yield _sse_event(
            "done",
            {
                "message_id": str(saved_id) if saved_id else None,
                "gemini_calls": final_state.get("gemini_calls", 0),
                "revised": bool(final_state.get("revised", False)),
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
