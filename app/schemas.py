"""Pydantic v2 request and response schemas for the LLM Gateway."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in an OpenAI-compatible chat completion request."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, description="Message text content.")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request payload."""

    model: str | None = Field(
        default=None,
        description="Target model identifier. Defaults to configured PRIMARY_MODEL.",
    )
    messages: list[ChatMessage] = Field(
        min_length=1,
        description="Ordered list of conversation messages.",
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = Field(default=False, description="Enable OpenAI-compatible SSE streaming.")


class ChatCompletionResponse(BaseModel):
    """Structured gateway response including telemetry and guardrail metadata."""

    content: str
    model_used: str
    cache_hit: bool
    pii_redacted: bool
    latency_ms: float
    estimated_cost_usd: float
    failover_used: bool = False


class HealthResponse(BaseModel):
    """Health check response reporting gateway and Redis status."""

    status: Literal["ok", "degraded"]
    redis: Literal["connected", "disconnected"]
    primary_model: str
    fallback_model: str


class CreateVirtualKeyRequest(BaseModel):
    """Request payload for creating a tenant virtual API key."""

    tenant_id: str = Field(min_length=1, max_length=128)
    monthly_budget_usd: float = Field(gt=0.0, description="Monthly spend cap in USD.")
    rpm_limit: int = Field(default=60, ge=1, description="Requests per minute allowed.")


class VirtualKeyResponse(BaseModel):
    """Virtual key metadata returned by admin endpoints."""

    id: str
    key_prefix: str
    tenant_id: str
    monthly_budget_usd: float
    rpm_limit: int
    is_active: bool
    created_at: str


class CreateVirtualKeyResponse(VirtualKeyResponse):
    """Response returned once when a virtual key is created, including the raw secret."""

    api_key: str


class AuditLogEntry(BaseModel):
    """Single immutable audit log record."""

    id: str
    timestamp: str
    tenant_id: str
    key_prefix: str | None
    model: str
    cache_hit: bool
    pii_redacted: bool
    pii_types: list[str]
    latency_ms: float
    estimated_cost_usd: float
    status_code: int
    failover_used: bool = False


class AuditLogListResponse(BaseModel):
    """Paginated audit log response."""

    items: list[AuditLogEntry]
    total: int
    limit: int
    offset: int


class TenantSummaryReport(BaseModel):
    """Aggregated FinOps and guardrail summary for a single tenant."""

    tenant_id: str
    total_requests: int
    cache_hits: int
    pii_redactions: int
    total_spend_usd: float
    estimated_cache_savings_usd: float


class SummaryReportResponse(BaseModel):
    """Aggregated FinOps and guardrail report across all tenants."""

    tenants: list[TenantSummaryReport]


class CircuitStatusEntry(BaseModel):
    """Circuit breaker status for a single upstream model."""

    model: str
    state: Literal["closed", "half_open", "open"]
    state_code: int
    failures: int
    opened_at: float | None = None


class CircuitsHealthResponse(BaseModel):
    """Response for GET /admin/health/circuits."""

    circuits: list[CircuitStatusEntry]
