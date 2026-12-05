"""Redis-backed Circuit Breaker per upstream LLM model."""

import json
import logging
import time
from dataclasses import dataclass
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.metrics import set_circuit_state

logger = logging.getLogger(__name__)

CircuitStateName = Literal["closed", "half_open", "open"]

STATE_CODE_MAP: dict[CircuitStateName, int] = {
    "closed": 0,
    "half_open": 1,
    "open": 2,
}


@dataclass(frozen=True, slots=True)
class CircuitStatus:
    """Snapshot of a model's circuit breaker state."""

    model: str
    state: CircuitStateName
    state_code: int
    failures: int
    opened_at: float | None = None


class CircuitBreaker:
    """Per-model Redis-backed Circuit Breaker (CLOSED -> OPEN -> HALF-OPEN)."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: int = 30,
    ) -> None:
        self._redis = redis_client
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_timeout = max(1, recovery_timeout_seconds)

    @staticmethod
    def _key(model: str) -> str:
        return f"llm:circuit:{model}"

    async def _read_raw(self, model: str) -> tuple[CircuitStateName, int, float | None]:
        try:
            raw = await self._redis.get(self._key(model))
        except RedisError as exc:
            logger.warning("Circuit read failed for model=%s: %s", model, exc)
            return "closed", 0, None

        if raw is None:
            return "closed", 0, None

        try:
            data = json.loads(raw)
            state = data.get("state", "closed")
            if state not in STATE_CODE_MAP:
                state = "closed"
            failures = int(data.get("failures", 0))
            opened_at = data.get("opened_at")
            return state, failures, float(opened_at) if opened_at is not None else None
        except (ValueError, TypeError):
            return "closed", 0, None

    async def _write_raw(
        self,
        model: str,
        state: CircuitStateName,
        failures: int,
        opened_at: float | None,
    ) -> None:
        payload = json.dumps(
            {
                "state": state,
                "failures": failures,
                "opened_at": opened_at,
            }
        )
        set_circuit_state(model, STATE_CODE_MAP[state])
        try:
            await self._redis.set(self._key(model), payload)
        except RedisError as exc:
            logger.warning("Circuit write failed for model=%s: %s", model, exc)

    async def get_status(self, model: str, now: float | None = None) -> CircuitStatus:
        """Return current circuit state, transitioning OPEN -> HALF-OPEN on timeout."""
        current_time = now if now is not None else time.time()
        state, failures, opened_at = await self._read_raw(model)

        if (
            state == "open"
            and opened_at is not None
            and (current_time - opened_at) >= self._recovery_timeout
        ):
            state = "half_open"
            await self._write_raw(model, state, failures, opened_at)
        else:
            set_circuit_state(model, STATE_CODE_MAP[state])

        return CircuitStatus(
            model=model,
            state=state,
            state_code=STATE_CODE_MAP[state],
            failures=failures,
            opened_at=opened_at,
        )

    async def is_open(self, model: str, now: float | None = None) -> bool:
        """Return True if the circuit is OPEN (blocking calls); HALF-OPEN allows a probe."""
        status = await self.get_status(model, now=now)
        return status.state == "open"

    async def record_success(self, model: str) -> CircuitStatus:
        """Reset circuit to CLOSED on a successful upstream call."""
        await self._write_raw(model, "closed", 0, None)
        return CircuitStatus(
            model=model,
            state="closed",
            state_code=STATE_CODE_MAP["closed"],
            failures=0,
            opened_at=None,
        )

    async def record_failure(self, model: str, now: float | None = None) -> CircuitStatus:
        """Record an upstream failure and trip to OPEN when threshold is reached."""
        current_time = now if now is not None else time.time()
        status = await self.get_status(model, now=current_time)

        if status.state == "half_open":
            await self._write_raw(model, "open", status.failures + 1, current_time)
            return CircuitStatus(
                model=model,
                state="open",
                state_code=STATE_CODE_MAP["open"],
                failures=status.failures + 1,
                opened_at=current_time,
            )

        new_failures = status.failures + 1
        if new_failures >= self._failure_threshold:
            await self._write_raw(model, "open", new_failures, current_time)
            return CircuitStatus(
                model=model,
                state="open",
                state_code=STATE_CODE_MAP["open"],
                failures=new_failures,
                opened_at=current_time,
            )

        await self._write_raw(model, "closed", new_failures, None)
        return CircuitStatus(
            model=model,
            state="closed",
            state_code=STATE_CODE_MAP["closed"],
            failures=new_failures,
            opened_at=None,
        )

    async def get_all_statuses(
        self,
        models: list[str],
        now: float | None = None,
    ) -> list[CircuitStatus]:
        """Return circuit statuses for the given list of unique model names."""
        seen: set[str] = set()
        results: list[CircuitStatus] = []
        for model in models:
            if model and model not in seen:
                seen.add(model)
                results.append(await self.get_status(model, now=now))
        return results
