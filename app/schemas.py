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


class ChatCompletionResponse(BaseModel):
    """Structured gateway response including telemetry and guardrail metadata."""

    content: str
    model_used: str
    cache_hit: bool
    pii_redacted: bool
    latency_ms: float
    estimated_cost_usd: float


class HealthResponse(BaseModel):
    """Health check response reporting gateway and Redis status."""

    status: Literal["ok", "degraded"]
    redis: Literal["connected", "disconnected"]
    primary_model: str
    fallback_model: str
