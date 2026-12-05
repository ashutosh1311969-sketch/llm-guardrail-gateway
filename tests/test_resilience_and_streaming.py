"""Unit tests for Milestone 4: Circuit Breaker, automatic failover, and SSE streaming."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from prometheus_client import REGISTRY

from app.admin import get_db
from app.circuit_breaker import CircuitBreaker
from app.config import Settings, get_settings
from app.db import GovernanceDB
from app.llm import GeminiGatewayClient
from app.main import app, get_llm_client, get_redis
from tests.test_api import FakeRedis


def _make_response(
    text: str = "ok",
    prompt_tokens: int = 200,
    output_tokens: int = 100,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        ),
    )


def _make_settings(
    *,
    failure_threshold: int = 2,
    recovery_timeout: int = 30,
) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-2.5-flash-lite",
        redis_url="redis://localhost:6379/0",
        rate_limit_per_min=50,
        cache_ttl_seconds=300,
        database_url=":memory:",
        admin_api_key="admin-secret",
        circuit_failure_threshold=failure_threshold,
        circuit_recovery_timeout_seconds=recovery_timeout,
    )


def _gauge_value(model: str) -> float:
    val = REGISTRY.get_sample_value("llm_gateway_circuit_state", {"model": model})
    return float(val) if val is not None else -1.0


async def test_circuit_breaker_closed_open_half_open_transitions() -> None:
    """Verify CLOSED -> OPEN -> HALF-OPEN -> CLOSED (and probe failure -> OPEN) transitions."""
    fake_redis = FakeRedis()
    breaker = CircuitBreaker(
        fake_redis,  # type: ignore[arg-type]
        failure_threshold=2,
        recovery_timeout_seconds=30,
    )
    model = "gemini-test-cb"

    s0 = await breaker.get_status(model, now=1000.0)
    assert s0.state == "closed"
    assert s0.state_code == 0
    assert _gauge_value(model) == 0.0

    # 1st failure keeps circuit closed
    s1 = await breaker.record_failure(model, now=1001.0)
    assert s1.state == "closed"
    assert s1.failures == 1

    # 2nd failure trips circuit to OPEN
    s2 = await breaker.record_failure(model, now=1002.0)
    assert s2.state == "open"
    assert s2.state_code == 2
    assert await breaker.is_open(model, now=1010.0) is True
    assert _gauge_value(model) == 2.0

    # After recovery timeout, circuit transitions to HALF-OPEN and allows a probe
    assert await breaker.is_open(model, now=1033.0) is False
    s3 = await breaker.get_status(model, now=1033.0)
    assert s3.state == "half_open"
    assert s3.state_code == 1
    assert _gauge_value(model) == 1.0

    # Probe failure trips immediately back to OPEN
    s4 = await breaker.record_failure(model, now=1034.0)
    assert s4.state == "open"
    assert _gauge_value(model) == 2.0

    # Wait recovery timeout again -> HALF-OPEN -> success resets to CLOSED
    assert await breaker.is_open(model, now=1065.0) is False
    s5 = await breaker.record_success(model)
    assert s5.state == "closed"
    assert s5.failures == 0
    assert _gauge_value(model) == 0.0


@pytest.fixture
async def resilience_client(
    tmp_path: Path,
) -> tuple[TestClient, FakeRedis, MagicMock, GovernanceDB]:
    """Provide TestClient wired with FakeRedis, mocked Gemini, and temp SQLite DB."""
    db_file = tmp_path / "resilience_test.db"
    db = GovernanceDB(f"sqlite+aiosqlite:///{db_file}")
    await db.connect()

    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    settings = _make_settings(failure_threshold=2, recovery_timeout=30)
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client
    app.dependency_overrides[get_db] = lambda: db

    try:
        with TestClient(app) as client:
            yield client, fake_redis, mock_genai, db
    finally:
        app.dependency_overrides.clear()
        await db.close()


def test_automatic_failover_opens_circuit_and_records_audit_log(
    resilience_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """Repeated 503s open primary circuit; subsequent requests route straight to fallback."""
    client, _, mock_genai, _ = resilience_client
    admin_headers = {"X-Admin-Key": "admin-secret"}

    err_503 = genai_errors.APIError(503, {"error": {"message": "overloaded"}})
    mock_genai.aio.models.generate_content = AsyncMock(
        side_effect=[
            err_503,
            _make_response("Fallback 1"),
            err_503,
            _make_response("Fallback 2"),
            _make_response("Fallback 3 direct"),
        ]
    )

    for idx in range(1, 4):
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": f"Prompt {idx}"}]},
            headers={"X-Tenant-ID": "tenant-cb"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_used"] == "gemini-2.5-flash-lite"
        assert body["failover_used"] is True

    # Call 1: primary (503) + fallback (200) = 2 calls
    # Call 2: primary (503 -> circuit OPEN) + fallback (200) = 2 calls
    # Call 3: primary skipped because circuit OPEN -> fallback (200) = 1 call
    assert mock_genai.aio.models.generate_content.await_count == 5

    # Check /admin/health/circuits shows primary OPEN and fallback CLOSED
    circuits_resp = client.get("/admin/health/circuits", headers=admin_headers)
    assert circuits_resp.status_code == 200
    circuits = {c["model"]: c for c in circuits_resp.json()["circuits"]}
    assert circuits["gemini-2.5-flash"]["state"] == "open"
    assert circuits["gemini-2.5-flash"]["state_code"] == 2
    assert circuits["gemini-2.5-flash-lite"]["state"] == "closed"
    assert circuits["gemini-2.5-flash-lite"]["state_code"] == 0

    # Verify audit_logs recorded failover_used=True
    logs_resp = client.get(
        "/admin/audit-logs",
        params={"tenant_id": "tenant-cb"},
        headers=admin_headers,
    )
    assert logs_resp.status_code == 200
    items = logs_resp.json()["items"]
    assert len(items) == 3
    assert all(item["failover_used"] is True for item in items)


def test_sse_streaming_with_chunk_boundary_pii_redaction_and_audit(
    resilience_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """SSE stream must redact PII split across chunks, reconcile budget, and log audit."""
    client, _, mock_genai, _ = resilience_client
    admin_headers = {"X-Admin-Key": "admin-secret"}

    key_resp = client.post(
        "/admin/keys",
        json={"tenant_id": "stream-tenant", "monthly_budget_usd": 5.0, "rpm_limit": 20},
        headers=admin_headers,
    )
    raw_key = key_resp.json()["api_key"]

    async def _fake_stream() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(text="Hello! Please contact alice", usage_metadata=None)
        yield SimpleNamespace(text="@example.com for support.", usage_metadata=None)
        yield SimpleNamespace(
            text=" Thanks!",
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50),
        )

    mock_genai.aio.models.generate_content_stream = AsyncMock(return_value=_fake_stream())

    resp = client.post(
        "/v1/chat/completions",
        json={
            "stream": True,
            "messages": [{"role": "user", "content": "Who do I contact?"}],
        },
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events: list[str] = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            events.append(line[len("data: ") :])

    assert events[-1] == "[DONE]"
    json_chunks = [json.loads(e) for e in events[:-1]]

    assembled = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in json_chunks
        if c["choices"][0]["delta"]
    )
    assert "alice@example.com" not in assembled
    assert "[REDACTED_EMAIL]" in assembled

    stop_chunk = json_chunks[-1]
    assert stop_chunk["choices"][0]["finish_reason"] == "stop"
    assert stop_chunk["pii_redacted"] is True
    assert stop_chunk["usage"]["estimated_cost_usd"] > 0.0

    # Verify audit log persisted after stream completed
    logs_resp = client.get(
        "/admin/audit-logs",
        params={"tenant_id": "stream-tenant"},
        headers=admin_headers,
    )
    assert logs_resp.status_code == 200
    items = logs_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["pii_redacted"] is True
    assert items[0]["pii_types"] == ["email"]
    assert items[0]["estimated_cost_usd"] > 0.0
    assert items[0]["status_code"] == 200
