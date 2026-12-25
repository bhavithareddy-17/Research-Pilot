"""Usage API schemas."""

from pydantic import BaseModel


class ModelQuotaStatus(BaseModel):
    model: str
    rpm_used: int
    rpm_limit: int
    rpd_used: int
    rpd_limit: int
    user_calls_today: int
    user_tokens_today: int


class UsageResponse(BaseModel):
    date_utc: str
    questions_used: int
    questions_limit: int
    questions_remaining: int
    uploads_used: int
    uploads_limit: int
    uploads_remaining: int
    models: list[ModelQuotaStatus]
