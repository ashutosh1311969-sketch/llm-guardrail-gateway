"""Redis-backed response caching and per-tenant sliding-window rate limiting."""

import hashlib
import json
import logging
import math
import time
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.schemas import ChatMessage

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 60


def build_cache_key(model: str, messages: list[ChatMessage]) -> str:
    """Build a deterministic SHA-256 cache key from model and redacted messages."""
    canonical = json.dumps(
        {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"llm:cache:{digest}"


async def get_cached_response(redis_client: Redis, key: str) -> dict[str, Any] | None:
    """Fetch a cached LLM response payload from Redis, returning None on miss or error."""
    try:
        raw = await redis_client.get(key)
    except RedisError as exc:
        logger.warning("Redis cache read failed for key=%s: %s", key, exc)
        return None

    if raw is None:
        return None

    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError as exc:
        logger.warning("Corrupt JSON in cache for key=%s: %s", key, exc)
    return None


async def set_cached_response(
    redis_client: Redis,
    key: str,
    payload: dict[str, Any],
    ttl_seconds: int,
) -> None:
    """Store an LLM response payload in Redis with the configured TTL."""
    if ttl_seconds <= 0:
        return
    try:
        await redis_client.set(key, json.dumps(payload), ex=ttl_seconds)
    except RedisError as exc:
        logger.warning("Redis cache write failed for key=%s: %s", key, exc)


async def check_rate_limit(
    redis_client: Redis,
    tenant_id: str,
    limit_per_min: int,
    now: float | None = None,
) -> tuple[bool, int]:
    """Enforce a per-tenant 60-second sliding-window rate limit in Redis.

    Returns ``(allowed, retry_after_seconds)``.
    """
    current_time = now if now is not None else time.time()
    window_start = current_time - _WINDOW_SECONDS
    key = f"llm:ratelimit:{tenant_id}"

    try:
        await redis_client.zremrangebyscore(key, 0, window_start)
        current_count = int(await redis_client.zcard(key))

        if current_count >= limit_per_min:
            oldest = await redis_client.zrange(key, 0, 0, withscores=True)
            if oldest:
                oldest_ts = float(oldest[0][1])
                retry_after = max(1, math.ceil(oldest_ts + _WINDOW_SECONDS - current_time))
            else:
                retry_after = _WINDOW_SECONDS
            return False, retry_after

        member = f"{current_time}:{uuid4().hex}"
        await redis_client.zadd(key, {member: current_time})
        await redis_client.expire(key, _WINDOW_SECONDS + 1)
        return True, 0
    except RedisError as exc:
        logger.warning("Redis rate-limit check failed for tenant=%s: %s", tenant_id, exc)
        # Fail open on transient Redis outage so the gateway stays available.
        return True, 0
