"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings shared by the FastAPI API and arq worker."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    app_name: str = "ResearchPilot"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_debug: bool = False
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Security
    secret_key: str = Field(
        default="change-me-to-a-64-char-random-hex-secret",
        min_length=16,
    )
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7
    cookie_secure: bool = False
    cookie_domain: str = ""
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080"
    )

    # Quotas & limits
    daily_question_limit_per_user: int = 10
    daily_upload_limit_per_user: int = 5
    login_rate_limit_per_minute: int = 10
    register_rate_limit_per_minute: int = 5
    upload_rate_limit_per_minute: int = 10
    max_upload_size_mb: int = 25
    max_pdf_pages: int = 100
    max_figures_per_paper: int = 10

    # PostgreSQL
    database_url: str = (
        "postgresql+asyncpg://researchpilot:change-me-postgres-password@postgres:5432/researchpilot"
    )

    # Redis
    redis_url: str = "redis://redis:6379/0"

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "researchpilot_chunks"
    qdrant_api_key: str = ""

    # Storage
    upload_dir: str = "/uploads"

    # ML service
    ml_service_url: str = "http://ml:8001"
    ml_timeout_seconds: float = 120.0
    embed_model: str = "BAAI/bge-m3"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    verifier_model: str = "cross-encoder/nli-deberta-v3-base"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_light_model: str = "gemini-3.1-flash-lite"
    gemini_main_rpm: int = 5
    gemini_main_rpd: int = 20
    gemini_light_rpm: int = 15
    gemini_light_rpd: int = 500

    # Readiness check timeout
    readiness_timeout_seconds: float = 3.0

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def sync_database_url(self) -> str:
        """Convert async PostgreSQL URL to psycopg sync URL for Alembic if needed."""
        if self.database_url.startswith("postgresql+asyncpg://"):
            return self.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
        return self.database_url

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def validate_production_safety(self) -> None:
        """Fail fast if unsafe placeholder settings are used in production."""
        if not self.is_production:
            return
        if self.secret_key.startswith("change-me") or len(self.secret_key) < 32:
            raise ValueError(
                "SECRET_KEY must be a strong random secret (>=32 chars) in production."
            )
        if not self.cookie_secure:
            raise ValueError("COOKIE_SECURE must be true in production.")
        if self.app_debug:
            raise ValueError("APP_DEBUG must be false in production.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
