"""Prometheus FinOps and guardrail metrics for the LLM Gateway."""

from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "llm_gateway_requests_total",
    "Total number of requests processed by the LLM gateway.",
    labelnames=["tenant_id", "model", "cache_hit", "status"],
)

PII_REDACTIONS_TOTAL = Counter(
    "llm_gateway_pii_redactions_total",
    "Total number of PII and secret items redacted from outbound prompts.",
    labelnames=["tenant_id", "pii_type"],
)

ESTIMATED_COST_USD_TOTAL = Counter(
    "llm_gateway_estimated_cost_usd_total",
    "Cumulative estimated upstream LLM cost in USD.",
    labelnames=["tenant_id", "model"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "llm_gateway_request_latency_seconds",
    "End-to-end gateway request latency in seconds.",
    labelnames=["model", "cache_hit"],
)

RATE_LIMIT_EXCEEDED_TOTAL = Counter(
    "llm_gateway_rate_limit_exceeded_total",
    "Total number of requests rejected due to per-tenant rate limits.",
    labelnames=["tenant_id"],
)

CIRCUIT_STATE = Gauge(
    "llm_gateway_circuit_state",
    "Circuit breaker state per upstream model (0=closed, 1=half_open, 2=open).",
    labelnames=["model"],
)


def record_request(
    *,
    tenant_id: str,
    model: str,
    cache_hit: bool,
    status: int | str,
    latency_seconds: float,
    estimated_cost_usd: float = 0.0,
) -> None:
    """Record request count, latency histogram, and estimated cost metrics."""
    cache_label = "true" if cache_hit else "false"
    REQUESTS_TOTAL.labels(
        tenant_id=tenant_id,
        model=model,
        cache_hit=cache_label,
        status=str(status),
    ).inc()
    REQUEST_LATENCY_SECONDS.labels(
        model=model,
        cache_hit=cache_label,
    ).observe(latency_seconds)
    if estimated_cost_usd > 0.0:
        ESTIMATED_COST_USD_TOTAL.labels(
            tenant_id=tenant_id,
            model=model,
        ).inc(estimated_cost_usd)


def record_pii_redactions(tenant_id: str, counts: dict[str, int]) -> None:
    """Increment per-type PII redaction counters for a tenant."""
    for pii_type, count in counts.items():
        if count > 0:
            PII_REDACTIONS_TOTAL.labels(tenant_id=tenant_id, pii_type=pii_type).inc(count)


def record_rate_limit_exceeded(tenant_id: str) -> None:
    """Increment rate-limit exceeded counter for a tenant."""
    RATE_LIMIT_EXCEEDED_TOTAL.labels(tenant_id=tenant_id).inc()


def set_circuit_state(model: str, state_code: int) -> None:
    """Update the Prometheus circuit state gauge for a model (0=closed, 1=half_open, 2=open)."""
    CIRCUIT_STATE.labels(model=model).set(state_code)


def render_metrics() -> Response:
    """Render Prometheus metrics in text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
