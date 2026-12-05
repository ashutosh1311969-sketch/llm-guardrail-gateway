"""API integration unit tests with mocked Redis and Google Gemini clients."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from redis.exceptions import ConnectionError as RedisConnectionError

from app.config import Settings, get_settings
from app.llm import GeminiGatewayClient
from app.main import app, get_llm_client, get_redis


class FakeRedis:
    """In-memory async Redis double supporting get/set/ping and ZSET rate limiting."""

    def __init__(self, fail_ping: bool = False) -> None:
        self.kv: dict[str, str] = {}
        self.zsets: dict[str, list[tuple[str, float]]] = {}
        self.fail_ping = fail_ping

    async def ping(self) -> bool:
        if self.fail_ping:
            raise RedisConnectionError("Redis unavailable")
        return True

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:  # noqa: ARG002
        self.kv[key] = value
        return True

    async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        entries = self.zsets.get(key, [])
        kept = [(m, s) for m, s in entries if not (min_score <= s <= max_score)]
        self.zsets[key] = kept
        return len(entries) - len(kept)

    async def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, []))

    async def zrange(
        self, key: str, start: int, end: int, withscores: bool = False
    ) -> list[tuple[str, float]] | list[str]:
        entries = sorted(self.zsets.get(key, []), key=lambda item: item[1])
        sliced = entries[start : None if end == -1 else end + 1]
        if withscores:
            return sliced
        return [m for m, _ in sliced]

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        entries = self.zsets.setdefault(key, [])
        for member, score in mapping.items():
            entries.append((member, score))
        return len(mapping)

    async def expire(self, key: str, seconds: int) -> bool:  # noqa: ARG002
        return True

    async def incrbyfloat(self, key: str, amount: float) -> float:
        current = float(self.kv.get(key, "0"))
        updated = current + amount
        self.kv[key] = str(updated)
        return updated

    async def eval(
        self,
        script: str,  # noqa: ARG002
        numkeys: int,  # noqa: ARG002
        key: str,
        increment_str: str,
        budget_str: str,
        ttl_str: str,  # noqa: ARG002
    ) -> list[object]:
        current = float(self.kv.get(key, "0"))
        increment = float(increment_str)
        budget = float(budget_str)
        if (current + increment) > budget:
            return [0, str(current)]
        updated = current + increment
        self.kv[key] = str(updated)
        return [1, str(updated)]

    async def aclose(self) -> None:
        return None


def _make_gemini_response(
    text: str, prompt_tokens: int = 100, output_tokens: int = 50
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        ),
    )


def _make_test_settings(rate_limit: int = 20) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-2.5-flash-lite",
        redis_url="redis://localhost:6379/0",
        rate_limit_per_min=rate_limit,
        cache_ttl_seconds=300,
    )


@pytest.fixture
def test_client() -> tuple[TestClient, FakeRedis, MagicMock]:
    """Provide a FastAPI TestClient wired with FakeRedis and a mocked Gemini SDK client."""
    fake_redis = FakeRedis()
    mock_genai_client = MagicMock()
    mock_genai_client.aio.models.generate_content = AsyncMock(
        return_value=_make_gemini_response("Mocked Gemini reply")
    )
    settings = _make_test_settings()
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai_client)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    with TestClient(app) as client:
        yield client, fake_redis, mock_genai_client

    app.dependency_overrides.clear()


def test_health_ok_and_degraded(test_client: tuple[TestClient, FakeRedis, MagicMock]) -> None:
    """GET /health should reflect Redis connectivity."""
    client, fake_redis, _ = test_client
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["redis"] == "connected"

    fake_redis.fail_ping = True
    degraded = client.get("/health")
    assert degraded.status_code == 200
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["redis"] == "disconnected"


def test_missing_tenant_header_returns_422(
    test_client: tuple[TestClient, FakeRedis, MagicMock],
) -> None:
    """Requests without X-Tenant-ID must be rejected."""
    client, _, _ = test_client
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert resp.status_code == 422


def test_pii_redaction_and_cache_hit_miss(
    test_client: tuple[TestClient, FakeRedis, MagicMock],
) -> None:
    """First call redacts PII before calling Gemini; second identical call hits Redis cache."""
    client, _, mock_genai = test_client
    payload = {
        "model": "gemini-2.5-flash",
        "messages": [
            {
                "role": "user",
                "content": (
                    "My email is alice@example.com and token is "
                    "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456."
                ),
            }
        ],
    }

    first = client.post("/v1/chat/completions", json=payload, headers={"X-Tenant-ID": "acme"})
    assert first.status_code == 200
    body1 = first.json()
    assert body1["content"] == "Mocked Gemini reply"
    assert body1["model_used"] == "gemini-2.5-flash"
    assert body1["cache_hit"] is False
    assert body1["pii_redacted"] is True
    assert body1["estimated_cost_usd"] > 0.0
    assert mock_genai.aio.models.generate_content.await_count == 1

    # Verify outbound prompt sent to Gemini had PII redacted.
    sent_contents = mock_genai.aio.models.generate_content.call_args.kwargs["contents"]
    sent_text = sent_contents[0].parts[0].text
    assert "alice@example.com" not in sent_text
    assert "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in sent_text
    assert "[REDACTED_EMAIL]" in sent_text
    assert "[REDACTED_GITHUB_TOKEN]" in sent_text

    # Second identical request should hit Redis cache and skip Gemini.
    second = client.post("/v1/chat/completions", json=payload, headers={"X-Tenant-ID": "acme"})
    assert second.status_code == 200
    body2 = second.json()
    assert body2["cache_hit"] is True
    assert body2["pii_redacted"] is True
    assert body2["estimated_cost_usd"] == 0.0
    assert mock_genai.aio.models.generate_content.await_count == 1


def test_rate_limiting_returns_429_with_retry_after() -> None:
    """Exceeding RATE_LIMIT_PER_MIN for a tenant returns 429 with Retry-After header."""
    fake_redis = FakeRedis()
    mock_genai_client = MagicMock()
    mock_genai_client.aio.models.generate_content = AsyncMock(
        return_value=_make_gemini_response("ok")
    )
    settings = _make_test_settings(rate_limit=2)
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai_client)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    try:
        with TestClient(app) as client:
            for idx in range(2):
                ok_resp = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": f"msg {idx}"}]},
                    headers={"X-Tenant-ID": "tenant-limited"},
                )
                assert ok_resp.status_code == 200

            blocked = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "msg 3"}]},
                headers={"X-Tenant-ID": "tenant-limited"},
            )
            assert blocked.status_code == 429
            assert int(blocked.headers["Retry-After"]) >= 1
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("status_code", [429, 503])
def test_fallback_model_on_primary_429_or_5xx(
    test_client: tuple[TestClient, FakeRedis, MagicMock],
    status_code: int,
) -> None:
    """Primary model 429 or 5xx errors must automatically fall back to FALLBACK_MODEL."""
    client, _, mock_genai = test_client

    api_error = genai_errors.APIError(status_code, {"error": {"message": "upstream failure"}})
    fallback_response = _make_gemini_response("Fallback reply")

    mock_genai.aio.models.generate_content = AsyncMock(side_effect=[api_error, fallback_response])

    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Explain DNS"}]},
        headers={"X-Tenant-ID": "tenant-fallback"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == "Fallback reply"
    assert data["model_used"] == "gemini-2.5-flash-lite"
    assert mock_genai.aio.models.generate_content.await_count == 2
    first_call_model = mock_genai.aio.models.generate_content.call_args_list[0].kwargs["model"]
    second_call_model = mock_genai.aio.models.generate_content.call_args_list[1].kwargs["model"]
    assert first_call_model == "gemini-2.5-flash"
    assert second_call_model == "gemini-2.5-flash-lite"


def test_non_retryable_error_does_not_fallback(
    test_client: tuple[TestClient, FakeRedis, MagicMock],
) -> None:
    """Non-429/5xx client errors (e.g. 400) should fail with 502 without fallback."""
    client, _, mock_genai = test_client
    api_error = genai_errors.APIError(400, {"error": {"message": "bad request"}})
    mock_genai.aio.models.generate_content = AsyncMock(side_effect=api_error)

    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Bad payload"}]},
        headers={"X-Tenant-ID": "tenant-err"},
    )
    assert resp.status_code == 502
    assert mock_genai.aio.models.generate_content.await_count == 1
