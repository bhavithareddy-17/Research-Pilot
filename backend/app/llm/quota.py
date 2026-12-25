"""Shared Gemini RPM and RPD quota tracking in Redis (or memory for tests)."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from redis.asyncio import from_url as redis_from_url

from app.core.config import get_settings


@dataclass(frozen=True, slots=True)
class QuotaReservation:
    allowed: bool
    scope: str | None = None  # "rpm" | "rpd" | None
    retry_after_seconds: int = 0
    rpm_used: int = 0
    rpd_used: int = 0


class QuotaTracker(Protocol):
    async def reserve(self, *, model: str, rpm_limit: int, rpd_limit: int) -> QuotaReservation: ...

    async def snapshot(self, *, model: str) -> tuple[int, int]: ...


def _seconds_until_next_utc_day(now: datetime) -> int:
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(int((tomorrow - now).total_seconds()), 1)


def _seconds_until_next_minute(now: datetime) -> int:
    return max(60 - now.second, 1)


_RESERVE_LUA = """
local rpm_key = KEYS[1]
local rpd_key = KEYS[2]
local rpm_limit = tonumber(ARGV[1])
local rpd_limit = tonumber(ARGV[2])
local rpm_ttl = tonumber(ARGV[3])
local rpd_ttl = tonumber(ARGV[4])

local rpm_cur = tonumber(redis.call('GET', rpm_key) or '0')
local rpd_cur = tonumber(redis.call('GET', rpd_key) or '0')

if rpd_cur >= rpd_limit then
    local ttl = redis.call('TTL', rpd_key)
    if ttl < 0 then ttl = rpd_ttl end
    return {0, 'rpd', ttl, rpm_cur, rpd_cur}
end

if rpm_cur >= rpm_limit then
    local ttl = redis.call('TTL', rpm_key)
    if ttl < 0 then ttl = rpm_ttl end
    return {0, 'rpm', ttl, rpm_cur, rpd_cur}
end

rpm_cur = redis.call('INCR', rpm_key)
if rpm_cur == 1 then redis.call('EXPIRE', rpm_key, rpm_ttl) end
rpd_cur = redis.call('INCR', rpd_key)
if rpd_cur == 1 then redis.call('EXPIRE', rpd_key, rpd_ttl) end

return {1, '', 0, rpm_cur, rpd_cur}
"""


class RedisQuotaTracker:
    """Atomic Redis RPM/RPD counters shared across FastAPI API and arq worker processes."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url or get_settings().redis_url
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = redis_from_url(  # type: ignore[no-untyped-call]
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
        return self._client

    @staticmethod
    def _keys(model: str, now: datetime) -> tuple[str, str]:
        minute_bucket = now.strftime("%Y%m%d%H%M")
        day_bucket = now.strftime("%Y%m%d")
        return f"rp:gemini:rpm:{model}:{minute_bucket}", f"rp:gemini:rpd:{model}:{day_bucket}"

    async def reserve(self, *, model: str, rpm_limit: int, rpd_limit: int) -> QuotaReservation:
        now = datetime.now(UTC)
        rpm_key, rpd_key = self._keys(model, now)
        rpm_ttl = _seconds_until_next_minute(now) + 2
        rpd_ttl = _seconds_until_next_utc_day(now) + 60
        client = self._get_client()
        raw = await client.eval(
            _RESERVE_LUA,
            2,
            rpm_key,
            rpd_key,
            str(rpm_limit),
            str(rpd_limit),
            str(rpm_ttl),
            str(rpd_ttl),
        )
        allowed = int(raw[0]) == 1
        scope = str(raw[1]) if raw[1] else None
        return QuotaReservation(
            allowed=allowed,
            scope=scope,
            retry_after_seconds=int(raw[2]),
            rpm_used=int(raw[3]),
            rpd_used=int(raw[4]),
        )

    async def snapshot(self, *, model: str) -> tuple[int, int]:
        now = datetime.now(UTC)
        rpm_key, rpd_key = self._keys(model, now)
        client = self._get_client()
        rpm_raw, rpd_raw = await client.mget(rpm_key, rpd_key)
        return int(rpm_raw or 0), int(rpd_raw or 0)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class InMemoryQuotaTracker:
    """In-memory RPM/RPD tracker for unit tests."""

    def __init__(self) -> None:
        self._rpm: dict[tuple[str, str], int] = {}
        self._rpd: dict[tuple[str, str], int] = {}

    async def reserve(self, *, model: str, rpm_limit: int, rpd_limit: int) -> QuotaReservation:
        now = datetime.now(UTC)
        m_key = (model, now.strftime("%Y%m%d%H%M"))
        d_key = (model, now.strftime("%Y%m%d"))
        rpm_cur = self._rpm.get(m_key, 0)
        rpd_cur = self._rpd.get(d_key, 0)

        if rpd_cur >= rpd_limit:
            return QuotaReservation(
                allowed=False,
                scope="rpd",
                retry_after_seconds=_seconds_until_next_utc_day(now),
                rpm_used=rpm_cur,
                rpd_used=rpd_cur,
            )
        if rpm_cur >= rpm_limit:
            return QuotaReservation(
                allowed=False,
                scope="rpm",
                retry_after_seconds=_seconds_until_next_minute(now),
                rpm_used=rpm_cur,
                rpd_used=rpd_cur,
            )

        self._rpm[m_key] = rpm_cur + 1
        self._rpd[d_key] = rpd_cur + 1
        return QuotaReservation(
            allowed=True,
            rpm_used=rpm_cur + 1,
            rpd_used=rpd_cur + 1,
        )

    async def snapshot(self, *, model: str) -> tuple[int, int]:
        now = datetime.now(UTC)
        return (
            self._rpm.get((model, now.strftime("%Y%m%d%H%M")), 0),
            self._rpd.get((model, now.strftime("%Y%m%d")), 0),
        )
