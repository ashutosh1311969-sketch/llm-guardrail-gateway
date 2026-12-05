"""Unit tests for Milestone 3 governance: virtual keys, Lua budget (402), and audit logs."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.admin import get_db
from app.config import Settings, get_settings
from app.db import GovernanceDB
from app.llm import GeminiGatewayClient
from app.main import app, get_llm_client, get_redis
from tests.test_api import FakeRedis


def _make_response(
    text: str = "ok",
    prompt_tokens: int = 1000,
    output_tokens: int = 500,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        ),
    )


def _make_gov_settings(admin_key: str = "super-secret-admin") -> Settings:
    return Settings(
        gemini_api_key="test-key",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-2.5-flash-lite",
        redis_url="redis://localhost:6379/0",
        rate_limit_per_min=20,
        cache_ttl_seconds=300,
        database_url=":memory:",
        admin_api_key=admin_key,
    )


@pytest.fixture
async def gov_client(
    tmp_path: Path,
) -> tuple[TestClient, FakeRedis, MagicMock, GovernanceDB]:
    """Provide a TestClient wired with FakeRedis, mocked Gemini, and a temp SQLite DB."""
    db_file = tmp_path / "governance_test.db"
    db = GovernanceDB(f"sqlite+aiosqlite:///{db_file}")
    await db.connect()

    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    mock_genai.aio.models.generate_content = AsyncMock(return_value=_make_response("Gov reply"))
    settings = _make_gov_settings()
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


def test_admin_endpoints_require_admin_api_key(
    gov_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """Admin endpoints must reject missing or invalid ADMIN_API_KEY."""
    client, _, _, _ = gov_client

    unauth = client.get("/admin/keys")
    assert unauth.status_code == 401

    wrong = client.get("/admin/keys", headers={"X-Admin-Key": "wrong-key"})
    assert wrong.status_code == 401

    ok = client.get("/admin/keys", headers={"X-Admin-Key": "super-secret-admin"})
    assert ok.status_code == 200
    assert ok.json() == []


def test_virtual_key_lifecycle_and_auth(
    gov_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """Creating, using, listing, and revoking a virtual key enforces 401 after revocation."""
    client, _, _, _ = gov_client
    admin_headers = {"X-Admin-Key": "super-secret-admin"}

    create_resp = client.post(
        "/admin/keys",
        json={"tenant_id": "acme-gov", "monthly_budget_usd": 5.0, "rpm_limit": 10},
        headers=admin_headers,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    raw_key = created["api_key"]
    key_id = created["id"]
    assert raw_key.startswith("gw_live_")
    assert created["tenant_id"] == "acme-gov"

    # Active virtual key succeeds without X-Tenant-ID header.
    chat_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello via virtual key"}]},
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["content"] == "Gov reply"

    # Invalid virtual key is rejected with 401.
    bad_key_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
        headers={"Authorization": "Bearer gw_live_nonexistent"},
    )
    assert bad_key_resp.status_code == 401

    # Revoke key and verify subsequent request returns 401.
    del_resp = client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "revoked"

    revoked_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "After revoke"}]},
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert revoked_resp.status_code == 401


def test_atomic_budget_exhaustion_returns_402(
    gov_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """Exceeding monthly_budget_usd must return HTTP 402 Payment Required before calling LLM."""
    client, _, mock_genai, _ = gov_client
    admin_headers = {"X-Admin-Key": "super-secret-admin"}

    # With 1000 prompt + 500 output tokens on gemini-2.5-flash:
    # cost = (1000/1e6)*0.15 + (500/1e6)*0.60 = 0.00015 + 0.00030 = 0.00045 USD.
    # Set budget to 0.0005 USD so the 1st call succeeds (0.00045) and 2nd uncached call hits 402.
    create_resp = client.post(
        "/admin/keys",
        json={"tenant_id": "budget-tenant", "monthly_budget_usd": 0.0005, "rpm_limit": 20},
        headers=admin_headers,
    )
    assert create_resp.status_code == 201
    raw_key = create_resp.json()["api_key"]

    first = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "First expensive prompt " * 10}]},
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert first.status_code == 200
    assert mock_genai.aio.models.generate_content.await_count == 1

    # Second distinct prompt would exceed 0.0006 USD -> 402 Payment Required, LLM not called.
    second = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Second expensive prompt " * 100}]},
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert second.status_code == 402
    assert "Monthly budget exceeded" in second.json()["detail"]
    assert mock_genai.aio.models.generate_content.await_count == 1


def test_audit_logs_and_summary_report_persistence(
    gov_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """Audit logs should persist every request and power /admin/reports/summary."""
    client, _, _, _ = gov_client
    admin_headers = {"X-Admin-Key": "super-secret-admin"}

    create_resp = client.post(
        "/admin/keys",
        json={"tenant_id": "audit-tenant", "monthly_budget_usd": 10.0, "rpm_limit": 20},
        headers=admin_headers,
    )
    raw_key = create_resp.json()["api_key"]

    payload = {
        "model": "gemini-2.5-flash",
        "messages": [{"role": "user", "content": "Contact alice@example.com for invoice"}],
    }

    # 1. Cache miss with PII redaction
    miss = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert miss.status_code == 200
    assert miss.json()["cache_hit"] is False
    assert miss.json()["pii_redacted"] is True

    # 2. Cache hit with same payload
    hit = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert hit.status_code == 200
    assert hit.json()["cache_hit"] is True

    # Verify paginated audit logs with tenant filter
    logs_resp = client.get(
        "/admin/audit-logs",
        params={"tenant_id": "audit-tenant", "limit": 1, "offset": 0},
        headers=admin_headers,
    )
    assert logs_resp.status_code == 200
    logs_data = logs_resp.json()
    assert logs_data["total"] == 2
    assert len(logs_data["items"]) == 1
    assert logs_data["items"][0]["tenant_id"] == "audit-tenant"
    assert logs_data["items"][0]["pii_types"] == ["email"]

    # Verify summary report aggregation
    summary_resp = client.get("/admin/reports/summary", headers=admin_headers)
    assert summary_resp.status_code == 200
    tenants = {t["tenant_id"]: t for t in summary_resp.json()["tenants"]}
    assert "audit-tenant" in tenants
    report = tenants["audit-tenant"]
    assert report["total_requests"] == 2
    assert report["cache_hits"] == 1
    assert report["pii_redactions"] == 2
    assert report["total_spend_usd"] > 0.0
    assert report["estimated_cache_savings_usd"] > 0.0
