"""Unit tests for Milestone 5: Control Plane Dashboard and FinOps Report Export."""

import csv
import io
import json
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


def _make_response(text: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50),
    )


def _make_settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-2.5-flash-lite",
        redis_url="redis://localhost:6379/0",
        rate_limit_per_min=50,
        cache_ttl_seconds=300,
        database_url=":memory:",
        admin_api_key="admin-secret",
    )


@pytest.fixture
async def dashboard_client(
    tmp_path: Path,
) -> tuple[TestClient, FakeRedis, MagicMock, GovernanceDB]:
    """Provide TestClient wired with FakeRedis, mocked Gemini, and temp SQLite DB."""
    db_file = tmp_path / "dashboard_test.db"
    db = GovernanceDB(f"sqlite+aiosqlite:///{db_file}")
    await db.connect()

    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    mock_genai.aio.models.generate_content = AsyncMock(return_value=_make_response("Report reply"))
    settings = _make_settings()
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


def test_dashboard_returns_200_html(
    dashboard_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """GET /dashboard must return 200 HTML with Control Plane UI assets."""
    client, _, _, _ = dashboard_client
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Enterprise LLM Guardrail Gateway" in resp.text
    assert "/admin/reports/export" in resp.text
    assert "/admin/health/circuits" in resp.text
    assert "sessionStorage" in resp.text


def test_export_reports_csv_and_json(
    dashboard_client: tuple[TestClient, FakeRedis, MagicMock, GovernanceDB],
) -> None:
    """GET /admin/reports/export must return downloadable CSV and JSON audit reports."""
    client, _, _, _ = dashboard_client
    admin_headers = {"X-Admin-Key": "admin-secret"}

    # Unauthenticated export must be rejected
    unauth = client.get("/admin/reports/export?format=csv")
    assert unauth.status_code == 401

    # Generate audit logs across two tenants
    r1 = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Email bob@example.com"}]},
        headers={"X-Tenant-ID": "tenant-alpha"},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Clean prompt"}]},
        headers={"X-Tenant-ID": "tenant-beta"},
    )
    assert r2.status_code == 200

    # Export CSV (all tenants)
    csv_resp = client.get("/admin/reports/export", params={"format": "csv"}, headers=admin_headers)
    assert csv_resp.status_code == 200
    assert csv_resp.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv_resp.headers["content-disposition"]
    assert "llm-gateway-audit-report.csv" in csv_resp.headers["content-disposition"]

    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 2
    tenants_in_csv = {row["tenant_id"] for row in rows}
    assert tenants_in_csv == {"tenant-alpha", "tenant-beta"}

    # Export JSON filtered by tenant_id
    json_resp = client.get(
        "/admin/reports/export",
        params={"format": "json", "tenant_id": "tenant-alpha"},
        headers=admin_headers,
    )
    assert json_resp.status_code == 200
    assert json_resp.headers["content-type"].startswith("application/json")
    assert "attachment" in json_resp.headers["content-disposition"]
    assert "llm-gateway-audit-report.json" in json_resp.headers["content-disposition"]

    data = json.loads(json_resp.text)
    assert data["tenant_id"] == "tenant-alpha"
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["tenant_id"] == "tenant-alpha"
    assert data["items"][0]["pii_types"] == ["email"]
