"""Usage and remaining daily quota endpoint (/api/v1/usage)."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.core.config import get_settings
from app.db.models import Conversation, Document, Message, Usage, User
from app.db.session import get_db_session
from app.llm.gemini import GeminiClient
from app.schemas.usage import ModelQuotaStatus, UsageResponse

router = APIRouter(tags=["usage"])


@router.get("/usage", response_model=UsageResponse)
async def get_usage(
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> UsageResponse:
    """Return remaining daily question/upload limits and Gemini quota snapshots."""
    settings = get_settings()
    now = datetime.now(UTC)
    today = now.date()
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    questions_used = int(
        (
            await session.execute(
                select(func.count(Message.id))
                .join(Conversation, Message.conversation_id == Conversation.id)
                .where(
                    Conversation.user_id == current_user.id,
                    Message.role == "user",
                    Message.created_at >= start_of_day,
                )
            )
        ).scalar_one()
        or 0
    )

    uploads_used = int(
        (
            await session.execute(
                select(func.count(Document.id)).where(
                    Document.user_id == current_user.id,
                    Document.created_at >= start_of_day,
                )
            )
        ).scalar_one()
        or 0
    )

    usage_rows = (
        await session.execute(
            select(Usage).where(Usage.user_id == current_user.id, Usage.date == today)
        )
    ).scalars().all()
    by_model = {row.model: row for row in usage_rows}

    gemini: GeminiClient = request.app.state.gemini_client
    models_out: list[ModelQuotaStatus] = []
    for model_name, rpm_lim, rpd_lim in (
        (settings.gemini_model, settings.gemini_main_rpm, settings.gemini_main_rpd),
        (settings.gemini_light_model, settings.gemini_light_rpm, settings.gemini_light_rpd),
    ):
        try:
            rpm_used, rpd_used = await gemini.quota_snapshot(model_name)
        except Exception:
            rpm_used, rpd_used = 0, 0
        row = by_model.get(model_name)
        models_out.append(
            ModelQuotaStatus(
                model=model_name,
                rpm_used=rpm_used,
                rpm_limit=rpm_lim,
                rpd_used=rpd_used,
                rpd_limit=rpd_lim,
                user_calls_today=row.calls if row else 0,
                user_tokens_today=row.tokens if row else 0,
            )
        )

    return UsageResponse(
        date_utc=today.isoformat(),
        questions_used=questions_used,
        questions_limit=settings.daily_question_limit_per_user,
        questions_remaining=max(0, settings.daily_question_limit_per_user - questions_used),
        uploads_used=uploads_used,
        uploads_limit=settings.daily_upload_limit_per_user,
        uploads_remaining=max(0, settings.daily_upload_limit_per_user - uploads_used),
        models=models_out,
    )
