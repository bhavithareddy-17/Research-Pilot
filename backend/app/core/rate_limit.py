"""Rate limiting abstractions backed by Redis (shared across workers) or memory (tests)."""

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from redis.asyncio import from_url as redis_from_url

from app.core.config import get_settings


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class RateLimiter(Protocol):
    async def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult: ...


_FIXED_WINDOW_LUA = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


class RedisRateLimiter:
    """Atomic fixed-window counter limiter in Redis."""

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

    async def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        client = self._get_client()
        redis_key = f"rp:rl:{key}"
        raw = await client.eval(_FIXED_WINDOW_LUA, 1, redis_key, str(window_seconds))
        count = int(raw[0])
        ttl = max(int(raw[1]), 1)
        allowed = count <= limit
        remaining = max(limit - count, 0)
        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            retry_after_seconds=0 if allowed else ttl,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class InMemoryRateLimiter:
    """Sliding-window in-memory limiter strictly for unit/integration tests."""

    def __init__(self) -> None:
        self._hits: dict[str, list[float]] = defaultdict(list)

    async def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - window_seconds
        bucket = [ts for ts in self._hits[key] if ts > cutoff]
        if len(bucket) >= limit:
            oldest = bucket[0]
            retry_after = max(math.ceil(window_seconds - (now - oldest)), 1)
            self._hits[key] = bucket
            return RateLimitResult(allowed=False, remaining=0, retry_after_seconds=retry_after)
        bucket.append(now)
        self._hits[key] = bucket
        return RateLimitResult(
            allowed=True,
            remaining=max(limit - len(bucket), 0),
            retry_after_seconds=0,
        )
