"""Single centralized Gemini client module (caching, retries, Redis quotas, usage tracking)."""

import asyncio
import hashlib
import random
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import LLMCache, Usage
from app.ingestion.figures import FIGURE_PROMPT
from app.llm.quota import QuotaTracker, RedisQuotaTracker

logger = structlog.get_logger(__name__)

_RETRY_DELAY_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


class QuotaExhaustedError(Exception):
    """Raised when the shared Gemini RPM or RPD quota is exhausted."""

    def __init__(self, *, model: str, scope: str, retry_after_seconds: int) -> None:
        self.model = model
        self.scope = scope
        self.retry_after_seconds = max(1, retry_after_seconds)
        window = "minute" if scope == "rpm" else "day"
        super().__init__(
            f"Gemini free-tier {window} quota for {model} is exhausted. "
            f"Please try again in about {self.retry_after_seconds} seconds."
        )


@dataclass(frozen=True, slots=True)
class GeminiResult:
    text: str
    model: str
    cached: bool
    tokens_in: int = 0
    tokens_out: int = 0


class GeminiTransport(Protocol):
    """Low-level transport wrapper over google-genai so tests can mock calls deterministically."""

    async def generate(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
        temperature: float = 0.1,
    ) -> tuple[str, int, int]: ...


def compute_cache_key(
    *,
    model: str,
    system_instruction: str,
    prompt: str,
    image_bytes: bytes | None = None,
) -> str:
    """SHA-256 hash of model, instructions, prompt, and raw image bytes."""
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update(system_instruction.encode("utf-8"))
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    h.update(b"\x00")
    if image_bytes:
        h.update(image_bytes)
    return h.hexdigest()


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_retryable(exc: Exception) -> bool:
    """Retry only 429, 5xx, and transient network errors."""
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError)):
        return True
    code = _extract_status_code(exc)
    if code is not None:
        return code == 429 or 500 <= code < 600
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "429" in msg or "unavailable" in msg


def _extract_retry_delay(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    if isinstance(headers, dict):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                pass
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return max(0.0, float(match.group(1)))
    return None


class GoogleGenAITransport:
    """Production transport using the official google-genai SDK."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key if api_key is not None else get_settings().gemini_api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if not self._api_key:
            raise QuotaExhaustedError(
                model=get_settings().gemini_model,
                scope="rpd",
                retry_after_seconds=3600,
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=30_000),
            )
        return self._client

    async def generate(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
        temperature: float = 0.1,
    ) -> tuple[str, int, int]:
        from google.genai import types

        client = self._get_client()
        contents: list[Any] = [prompt]
        if image_bytes is not None:
            contents.append(
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=image_mime or "image/png",
                )
            )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )

        def _call() -> Any:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

        resp = await asyncio.wait_for(asyncio.to_thread(_call), timeout=35.0)
        text = str(getattr(resp, "text", "") or "")
        usage = getattr(resp, "usage_metadata", None)
        tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, tokens_in, tokens_out


class GeminiClient:
    """Centralized client enforcing cache, retries with jitter, Redis RPM/RPD, and usage logs."""

    def __init__(
        self,
        *,
        transport: GeminiTransport | None = None,
        quota_tracker: QuotaTracker | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        self._transport = transport or GoogleGenAITransport()
        self._quota = quota_tracker or RedisQuotaTracker()
        self._max_retries = max_retries
        self._base_delay = base_delay

    def _limits_for_model(self, model: str) -> tuple[int, int]:
        settings = get_settings()
        if model == settings.gemini_light_model:
            return settings.gemini_light_rpm, settings.gemini_light_rpd
        return settings.gemini_main_rpm, settings.gemini_main_rpd

    async def _record_usage(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        model: str,
        tokens: int,
    ) -> None:
        today = datetime.now(UTC).date()
        result = await session.execute(
            select(Usage).where(
                Usage.user_id == user_id,
                Usage.date == today,
                Usage.model == model,
            )
        )
        row = result.scalar_one_or_none()
        if row is None:
            session.add(
                Usage(
                    user_id=user_id,
                    date=today,
                    model=model,
                    calls=1,
                    tokens=tokens,
                )
            )
        else:
            row.calls += 1
            row.tokens += tokens
        await session.flush()

    async def generate(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        prompt: str,
        system_instruction: str = "",
        model: str | None = None,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
        temperature: float = 0.1,
    ) -> GeminiResult:
        settings = get_settings()
        chosen_model = model or settings.gemini_model
        cache_key = compute_cache_key(
            model=chosen_model,
            system_instruction=system_instruction,
            prompt=prompt,
            image_bytes=image_bytes,
        )

        # 1. Per-user cache check (strictly scoped by user_id)
        cached_res = await session.execute(
            select(LLMCache).where(
                LLMCache.user_id == user_id,
                LLMCache.cache_key == cache_key,
            )
        )
        cached_row = cached_res.scalar_one_or_none()
        if cached_row is not None:
            return GeminiResult(
                text=cached_row.response_text,
                model=chosen_model,
                cached=True,
                tokens_in=cached_row.tokens_in,
                tokens_out=cached_row.tokens_out,
            )

        # 2. Global shared RPM/RPD reservation in Redis
        rpm_limit, rpd_limit = self._limits_for_model(chosen_model)
        reservation = await self._quota.reserve(
            model=chosen_model,
            rpm_limit=rpm_limit,
            rpd_limit=rpd_limit,
        )
        if not reservation.allowed:
            raise QuotaExhaustedError(
                model=chosen_model,
                scope=reservation.scope or "rpm",
                retry_after_seconds=reservation.retry_after_seconds,
            )

        # 3. Call with bounded retry (429, 5xx, transient network only) + jitter
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                text, tokens_in, tokens_out = await self._transport.generate(
                    model=chosen_model,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    image_bytes=image_bytes,
                    image_mime=image_mime,
                    temperature=temperature,
                )
                break
            except QuotaExhaustedError:
                raise
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt >= self._max_retries:
                    if _extract_status_code(exc) == 429 or "resource_exhausted" in str(exc).lower():
                        delay = _extract_retry_delay(exc) or 60.0
                        raise QuotaExhaustedError(
                            model=chosen_model,
                            scope="rpm",
                            retry_after_seconds=int(delay),
                        ) from exc
                    raise
                server_delay = _extract_retry_delay(exc)
                exp_delay = self._base_delay * (2**attempt)
                jitter = random.uniform(0.0, 0.4 * exp_delay)
                sleep_for = min(
                    server_delay if server_delay is not None else exp_delay + jitter,
                    30.0,
                )
                logger.warning(
                    "gemini_retry",
                    model=chosen_model,
                    attempt=attempt + 1,
                    delay_seconds=round(sleep_for, 2),
                    exc_type=type(exc).__name__,
                )
                await asyncio.sleep(sleep_for)
        else:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("Gemini call failed unexpectedly.")

        # 4. Persist cache + usage (never log prompt or response text)
        session.add(
            LLMCache(
                user_id=user_id,
                cache_key=cache_key,
                model=chosen_model,
                response_text=text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
        )
        await self._record_usage(
            session,
            user_id=user_id,
            model=chosen_model,
            tokens=tokens_in + tokens_out,
        )
        await session.commit()

        logger.info(
            "gemini_call_ok",
            model=chosen_model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
        return GeminiResult(
            text=text,
            model=chosen_model,
            cached=False,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    async def quota_snapshot(self, model: str) -> tuple[int, int]:
        return await self._quota.snapshot(model=model)

    async def close(self) -> None:
        close_fn = getattr(self._quota, "close", None)
        if callable(close_fn):
            await close_fn()


class GeminiFigureDescriber:
    """Adapter connecting the centralized GeminiClient to Phase 3's FigureDescriber protocol."""

    def __init__(self, gemini_client: GeminiClient) -> None:
        self._gemini = gemini_client

    async def describe(
        self,
        *,
        user_id: uuid.UUID,
        image_bytes: bytes,
        image_ext: str,
        caption: str | None,
    ) -> str | None:
        from app.db.session import get_session_factory

        settings = get_settings()
        mime = f"image/{'jpeg' if image_ext.lower() in ('jpg', 'jpeg') else image_ext.lower()}"
        prompt = FIGURE_PROMPT
        if caption:
            prompt = f"{FIGURE_PROMPT}\n\nCaption: {caption}"
        factory = get_session_factory()
        async with factory() as session:
            result = await self._gemini.generate(
                session,
                user_id=user_id,
                prompt=prompt,
                system_instruction="Describe only what is visibly depicted in the image.",
                model=settings.gemini_light_model,
                image_bytes=image_bytes,
                image_mime=mime,
                temperature=0.1,
            )
        return result.text
