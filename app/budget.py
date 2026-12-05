"""Atomic Redis Lua-based monthly spend budget enforcement per tenant."""

import logging
from datetime import UTC, datetime

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.llm import estimate_cost_usd
from app.schemas import ChatMessage

logger = logging.getLogger(__name__)

_MONTHLY_TTL_SECONDS = 35 * 24 * 60 * 60

# Atomic check-and-increment Lua script.
# KEYS[1] = budget key
# ARGV[1] = increment amount (USD)
# ARGV[2] = monthly budget limit (USD)
# ARGV[3] = TTL in seconds
# Returns {1, new_spend_str} if allowed, {0, current_spend_str} if budget would be exceeded.
BUDGET_CHECK_AND_INCREMENT_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local increment = tonumber(ARGV[1])
local budget = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])

if (current + increment) > budget then
    return {0, tostring(current)}
end

local updated = current + increment
redis.call('SET', KEYS[1], tostring(updated))
if ttl > 0 and redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], ttl)
end
return {1, tostring(updated)}
"""


def build_budget_key(tenant_id: str, now: datetime | None = None) -> str:
    """Return the monthly Redis budget key for a tenant (``llm:budget:<tenant>:<YYYY-MM>``)."""
    dt = now or datetime.now(UTC)
    return f"llm:budget:{tenant_id}:{dt.strftime('%Y-%m')}"


def estimate_precall_cost_usd(model: str, messages: list[ChatMessage]) -> float:
    """Estimate minimum pre-call USD cost from prompt character length."""
    total_chars = sum(len(m.content) for m in messages)
    est_input_tokens = max(1, total_chars // 4)
    return max(1e-8, estimate_cost_usd(model, est_input_tokens, 0))


async def check_and_increment_budget(
    *,
    redis_client: Redis,
    tenant_id: str,
    increment_usd: float,
    monthly_budget_usd: float,
    now: datetime | None = None,
) -> tuple[bool, float]:
    """Atomically check and increment tenant monthly spend in Redis.

    Returns ``(allowed, current_or_updated_spend_usd)``.
    """
    key = build_budget_key(tenant_id, now=now)
    try:
        result = await redis_client.eval(
            BUDGET_CHECK_AND_INCREMENT_LUA,
            1,
            key,
            f"{increment_usd:.10f}",
            f"{monthly_budget_usd:.10f}",
            str(_MONTHLY_TTL_SECONDS),
        )
        allowed = bool(int(result[0]))
        spend = float(result[1])
        return allowed, spend
    except RedisError as exc:
        logger.warning("Redis budget check failed for tenant=%s: %s", tenant_id, exc)
        # Fail open on transient Redis errors to preserve availability.
        return True, 0.0


async def adjust_budget_spend(
    *,
    redis_client: Redis,
    tenant_id: str,
    delta_usd: float,
    now: datetime | None = None,
) -> None:
    """Adjust monthly spend in Redis by ``actual_cost - reserved_cost`` after LLM call."""
    if abs(delta_usd) < 1e-12:
        return
    key = build_budget_key(tenant_id, now=now)
    try:
        await redis_client.incrbyfloat(key, delta_usd)
    except RedisError as exc:
        logger.warning("Redis budget reconciliation failed for tenant=%s: %s", tenant_id, exc)
