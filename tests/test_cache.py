"""Unit tests for Redis caching and per-tenant sliding-window rate limiting."""

import json
from unittest.mock import AsyncMock

from app.cache import (
    build_cache_key,
    check_rate_limit,
    get_cached_response,
    set_cached_response,
)
from app.schemas import ChatMessage


def test_build_cache_key_deterministic_and_model_scoped() -> None:
    """Cache key should be deterministic and change when model or content changes."""
    msgs = [ChatMessage(role="user", content="hello")]
    k1 = build_cache_key("gemini-2.5-flash", msgs)
    k2 = build_cache_key("gemini-2.5-flash", msgs)
    k3 = build_cache_key("gemini-2.5-flash-lite", msgs)
    assert k1 == k2
    assert k1 != k3
    assert k1.startswith("llm:cache:")


async def test_cache_get_hit_and_miss() -> None:
    """get_cached_response should parse JSON on hit and return None on miss."""
    mock_redis = AsyncMock()
    mock_redis.get.return_value = None
    assert await get_cached_response(mock_redis, "llm:cache:abc") is None

    payload = {"content": "ok", "model_used": "gemini-2.5-flash"}
    mock_redis.get.return_value = json.dumps(payload)
    assert await get_cached_response(mock_redis, "llm:cache:abc") == payload


async def test_set_cached_response_sets_ttl() -> None:
    """set_cached_response should write JSON with the configured TTL."""
    mock_redis = AsyncMock()
    payload = {"content": "hello", "model_used": "gemini-2.5-flash"}
    await set_cached_response(mock_redis, "llm:cache:xyz", payload, ttl_seconds=300)
    mock_redis.set.assert_awaited_once_with("llm:cache:xyz", json.dumps(payload), ex=300)


async def test_rate_limit_allows_under_limit() -> None:
    """Requests under limit_per_min should be allowed and recorded in Redis ZSET."""
    mock_redis = AsyncMock()
    mock_redis.zcard.return_value = 5

    allowed, retry_after = await check_rate_limit(
        mock_redis, tenant_id="tenant-a", limit_per_min=20, now=1000.0
    )
    assert allowed is True
    assert retry_after == 0
    mock_redis.zadd.assert_awaited_once()
    mock_redis.expire.assert_awaited_once()


async def test_rate_limit_blocks_when_exceeded_with_retry_after() -> None:
    """Requests at or above limit_per_min should be rejected with Retry-After."""
    mock_redis = AsyncMock()
    mock_redis.zcard.return_value = 20
    mock_redis.zrange.return_value = [("955.0:abc", 955.0)]

    allowed, retry_after = await check_rate_limit(
        mock_redis, tenant_id="tenant-a", limit_per_min=20, now=1000.0
    )
    assert allowed is False
    assert retry_after == 15
    mock_redis.zadd.assert_not_awaited()
