"""FastAPI entrypoint for the Enterprise LLM Gateway & Guardrail Proxy."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from google.genai import errors as genai_errors
from redis.asyncio import Redis, from_url
from redis.exceptions import RedisError

from app.cache import (
    build_cache_key,
    check_rate_limit,
    get_cached_response,
    set_cached_response,
)
from app.config import Settings, get_settings
from app.guardrails import redact_messages
from app.llm import GeminiGatewayClient
from app.schemas import ChatCompletionRequest, ChatCompletionResponse, HealthResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and tear down shared Redis and Gemini clients."""
    settings = get_settings()
    redis_client: Redis = from_url(settings.redis_url, decode_responses=True)
    app.state.redis = redis_client
    app.state.llm_client = GeminiGatewayClient(settings=settings)
    try:
        yield
    finally:
        await redis_client.aclose()


app = FastAPI(
    title="Enterprise LLM Gateway & Guardrail Proxy",
    version="0.1.0",
    lifespan=lifespan,
)


def get_redis(request: Request) -> Redis:
    """Dependency returning the shared async Redis client."""
    return request.app.state.redis


def get_llm_client(request: Request) -> GeminiGatewayClient:
    """Dependency returning the shared Gemini gateway client."""
    return request.app.state.llm_client


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[Redis, Depends(get_redis)],
) -> HealthResponse:
    """Report gateway liveness and Redis connectivity."""
    redis_status: str = "connected"
    overall_status: str = "ok"
    try:
        await redis_client.ping()
    except RedisError:
        redis_status = "disconnected"
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,  # type: ignore[arg-type]
        redis=redis_status,  # type: ignore[arg-type]
        primary_model=settings.primary_model,
        fallback_model=settings.fallback_model,
    )


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["proxy"],
)
async def chat_completions(
    payload: ChatCompletionRequest,
    x_tenant_id: Annotated[str, Header(..., alias="X-Tenant-ID", min_length=1)],
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[Redis, Depends(get_redis)],
    llm_client: Annotated[GeminiGatewayClient, Depends(get_llm_client)],
) -> ChatCompletionResponse | JSONResponse:
    """Proxy chat completions with rate limiting, PII redaction, caching, and fallback."""
    start_ns = time.perf_counter_ns()

    allowed, retry_after = await check_rate_limit(
        redis_client=redis_client,
        tenant_id=x_tenant_id,
        limit_per_min=settings.rate_limit_per_min,
    )
    if not allowed:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": f"Rate limit exceeded for tenant '{x_tenant_id}'."},
            headers={"Retry-After": str(retry_after)},
        )

    target_model = payload.model or settings.primary_model
    redacted_messages, pii_redacted = redact_messages(payload.messages)
    cache_key = build_cache_key(target_model, redacted_messages)

    cached = await get_cached_response(redis_client, cache_key)
    if cached is not None:
        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 2)
        return ChatCompletionResponse(
            content=str(cached["content"]),
            model_used=str(cached["model_used"]),
            cache_hit=True,
            pii_redacted=pii_redacted,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )

    try:
        result = await llm_client.generate(
            model=target_model,
            messages=redacted_messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
    except genai_errors.APIError as exc:
        logger.error("Gemini API error: status=%s message=%s", exc.code, exc.message)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream LLM provider error (status={exc.code}).",
        ) from exc

    await set_cached_response(
        redis_client=redis_client,
        key=cache_key,
        payload={
            "content": result.content,
            "model_used": result.model_used,
            "estimated_cost_usd": result.estimated_cost_usd,
        },
        ttl_seconds=settings.cache_ttl_seconds,
    )

    latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 2)
    return ChatCompletionResponse(
        content=result.content,
        model_used=result.model_used,
        cache_hit=False,
        pii_redacted=pii_redacted,
        latency_ms=latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
    )
