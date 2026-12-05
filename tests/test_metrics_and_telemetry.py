"""Unit tests for Prometheus FinOps metrics and OpenTelemetry tracing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY

from app.config import Settings, get_settings
from app.llm import GeminiGatewayClient
from app.main import app, get_llm_client, get_redis
from tests.test_api import FakeRedis


def _metric_value(metric_name: str, labels: dict[str, str]) -> float:
    """Read current sample value from the default Prometheus registry."""
    val = REGISTRY.get_sample_value(metric_name, labels)
    return float(val) if val is not None else 0.0


def _make_settings(rate_limit: int = 20) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        primary_model="gemini-2.5-flash",
        fallback_model="gemini-2.5-flash-lite",
        redis_url="redis://localhost:6379/0",
        rate_limit_per_min=rate_limit,
        cache_ttl_seconds=300,
    )


def _make_response(text: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50),
    )


def test_metrics_increment_on_cache_miss_hit_and_pii_redaction() -> None:
    """Verify /metrics increments on cache miss, cache hit, PII redaction, and latency."""
    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    mock_genai.aio.models.generate_content = AsyncMock(return_value=_make_response("Metric reply"))
    settings = _make_settings()
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    tenant = "tenant-metrics-1"
    model = "gemini-2.5-flash"

    miss_before = _metric_value(
        "llm_gateway_requests_total",
        {"tenant_id": tenant, "model": model, "cache_hit": "false", "status": "200"},
    )
    hit_before = _metric_value(
        "llm_gateway_requests_total",
        {"tenant_id": tenant, "model": model, "cache_hit": "true", "status": "200"},
    )
    email_before = _metric_value(
        "llm_gateway_pii_redactions_total",
        {"tenant_id": tenant, "pii_type": "email"},
    )
    cost_before = _metric_value(
        "llm_gateway_estimated_cost_usd_total",
        {"tenant_id": tenant, "model": model},
    )
    latency_miss_count_before = _metric_value(
        "llm_gateway_request_latency_seconds_count",
        {"model": model, "cache_hit": "false"},
    )

    try:
        with TestClient(app) as client:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "Reach me at dev@example.com"}],
            }

            first = client.post(
                "/v1/chat/completions", json=payload, headers={"X-Tenant-ID": tenant}
            )
            assert first.status_code == 200
            assert first.json()["cache_hit"] is False

            second = client.post(
                "/v1/chat/completions", json=payload, headers={"X-Tenant-ID": tenant}
            )
            assert second.status_code == 200
            assert second.json()["cache_hit"] is True

            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "llm_gateway_requests_total" in metrics_resp.text
            assert "llm_gateway_pii_redactions_total" in metrics_resp.text
            assert "llm_gateway_estimated_cost_usd_total" in metrics_resp.text
            assert "llm_gateway_request_latency_seconds" in metrics_resp.text
            assert "llm_gateway_rate_limit_exceeded_total" in metrics_resp.text
    finally:
        app.dependency_overrides.clear()

    miss_after = _metric_value(
        "llm_gateway_requests_total",
        {"tenant_id": tenant, "model": model, "cache_hit": "false", "status": "200"},
    )
    hit_after = _metric_value(
        "llm_gateway_requests_total",
        {"tenant_id": tenant, "model": model, "cache_hit": "true", "status": "200"},
    )
    email_after = _metric_value(
        "llm_gateway_pii_redactions_total",
        {"tenant_id": tenant, "pii_type": "email"},
    )
    cost_after = _metric_value(
        "llm_gateway_estimated_cost_usd_total",
        {"tenant_id": tenant, "model": model},
    )
    latency_miss_count_after = _metric_value(
        "llm_gateway_request_latency_seconds_count",
        {"model": model, "cache_hit": "false"},
    )

    assert miss_after == miss_before + 1.0
    assert hit_after == hit_before + 1.0
    assert email_after == email_before + 2.0
    assert cost_after > cost_before
    assert latency_miss_count_after == latency_miss_count_before + 1.0


def test_metrics_increment_on_rate_limit_429() -> None:
    """Verify /metrics increments rate limit and 429 request counters when throttled."""
    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    mock_genai.aio.models.generate_content = AsyncMock(return_value=_make_response("ok"))
    settings = _make_settings(rate_limit=1)
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    tenant = "tenant-metrics-429"
    rl_before = _metric_value("llm_gateway_rate_limit_exceeded_total", {"tenant_id": tenant})
    req_429_before = _metric_value(
        "llm_gateway_requests_total",
        {
            "tenant_id": tenant,
            "model": "gemini-2.5-flash",
            "cache_hit": "false",
            "status": "429",
        },
    )

    try:
        with TestClient(app) as client:
            ok_resp = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "first"}]},
                headers={"X-Tenant-ID": tenant},
            )
            assert ok_resp.status_code == 200

            blocked_resp = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "second"}]},
                headers={"X-Tenant-ID": tenant},
            )
            assert blocked_resp.status_code == 429
    finally:
        app.dependency_overrides.clear()

    rl_after = _metric_value("llm_gateway_rate_limit_exceeded_total", {"tenant_id": tenant})
    req_429_after = _metric_value(
        "llm_gateway_requests_total",
        {
            "tenant_id": tenant,
            "model": "gemini-2.5-flash",
            "cache_hit": "false",
            "status": "429",
        },
    )

    assert rl_after == rl_before + 1.0
    assert req_429_after == req_429_before + 1.0


def test_opentelemetry_spans_recorded_across_pipeline() -> None:
    """Verify OpenTelemetry spans are created for redaction, cache lookup, and LLM call."""
    fake_redis = FakeRedis()
    mock_genai = MagicMock()
    mock_genai.aio.models.generate_content = AsyncMock(return_value=_make_response("traced"))
    settings = _make_settings()
    llm_client = GeminiGatewayClient(settings=settings, client=mock_genai)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    exporter = InMemorySpanExporter()
    try:
        with TestClient(app) as client:
            app.state.tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
            resp = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hello telemetry"}]},
                headers={"X-Tenant-ID": "tenant-otel"},
            )
            assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()

    span_names = {span.name for span in exporter.get_finished_spans()}
    assert "guardrail.redact_pii" in span_names
    assert "cache.lookup" in span_names
    assert "llm.generate" in span_names
