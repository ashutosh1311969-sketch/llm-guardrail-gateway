"""FastAPI entrypoint for the Enterprise LLM Gateway & Guardrail Proxy."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from google.genai import errors as genai_errors
from redis.asyncio import Redis, from_url
from redis.exceptions import RedisError

from app.admin import get_db
from app.admin import router as admin_router
from app.budget import (
    adjust_budget_spend,
    check_and_increment_budget,
    estimate_precall_cost_usd,
)
from app.cache import (
    build_cache_key,
    check_rate_limit,
    get_cached_response,
    set_cached_response,
)
from app.config import Settings, get_settings
from app.db import GovernanceDB
from app.guardrails import redact_messages_with_counts
from app.llm import GeminiGatewayClient
from app.metrics import (
    record_pii_redactions,
    record_rate_limit_exceeded,
    record_request,
    render_metrics,
)
from app.schemas import ChatCompletionRequest, ChatCompletionResponse, HealthResponse
from app.telemetry import configure_telemetry, get_tracer

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and tear down shared Redis, SQLite DB, Gemini, and telemetry providers."""
    settings = get_settings()
    tracer_provider = configure_telemetry(app, settings)
    redis_client: Redis = from_url(settings.redis_url, decode_responses=True)
    db = GovernanceDB(settings.database_url)
    await db.connect()
    app.state.redis = redis_client
    app.state.db = db
    app.state.llm_client = GeminiGatewayClient(settings=settings)
    app.state.tracer_provider = tracer_provider
    try:
        yield
    finally:
        await redis_client.aclose()
        await db.close()
        tracer_provider.force_flush()


app = FastAPI(
    title="Enterprise LLM Gateway & Guardrail Proxy",
    version="0.2.0",
    lifespan=lifespan,
)
app.include_router(admin_router)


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


@app.get("/metrics", tags=["observability"], include_in_schema=True)
async def metrics() -> Response:
    """Expose Prometheus FinOps and guardrail metrics."""
    return render_metrics()


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["proxy"],
)
async def chat_completions(
    payload: ChatCompletionRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[Redis, Depends(get_redis)],
    llm_client: Annotated[GeminiGatewayClient, Depends(get_llm_client)],
    db: Annotated[GovernanceDB, Depends(get_db)],
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> ChatCompletionResponse | JSONResponse:
    """Proxy chat completions with auth, rate limiting, PII redaction, budget, and caching."""
    start_ns = time.perf_counter_ns()
    tracer = get_tracer()
    target_model = payload.model or settings.primary_model

    key_prefix: str | None = None
    monthly_budget_usd: float | None = None
    rpm_limit = settings.rate_limit_per_min

    if authorization and authorization.lower().startswith("bearer "):
        raw_key = authorization[7:].strip()
        vkey = await db.get_virtual_key_by_raw(raw_key)
        if vkey is None or not vkey.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or inactive virtual key.",
            )
        tenant_id = vkey.tenant_id
        key_prefix = vkey.key_prefix
        rpm_limit = vkey.rpm_limit
        monthly_budget_usd = vkey.monthly_budget_usd
    elif x_tenant_id and len(x_tenant_id.strip()) > 0:
        tenant_id = x_tenant_id.strip()
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Either Authorization Bearer virtual key or X-Tenant-ID header is required.",
        )

    allowed, retry_after = await check_rate_limit(
        redis_client=redis_client,
        tenant_id=tenant_id,
        limit_per_min=rpm_limit,
    )
    if not allowed:
        elapsed_ns = time.perf_counter_ns() - start_ns
        latency_ms = round(elapsed_ns / 1_000_000, 2)
        record_rate_limit_exceeded(tenant_id)
        record_request(
            tenant_id=tenant_id,
            model=target_model,
            cache_hit=False,
            status=status.HTTP_429_TOO_MANY_REQUESTS,
            latency_seconds=elapsed_ns / 1_000_000_000,
        )
        await db.record_audit_log(
            tenant_id=tenant_id,
            key_prefix=key_prefix,
            model=target_model,
            cache_hit=False,
            pii_redacted=False,
            pii_types=[],
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": f"Rate limit exceeded for tenant '{tenant_id}'."},
            headers={"Retry-After": str(retry_after)},
        )

    with tracer.start_as_current_span("guardrail.redact_pii") as span:
        redacted_messages, pii_redacted, pii_counts = redact_messages_with_counts(payload.messages)
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("pii.redacted", pii_redacted)
        if pii_counts:
            record_pii_redactions(tenant_id, pii_counts)
    pii_types = list(pii_counts.keys())

    cache_key = build_cache_key(target_model, redacted_messages)

    with tracer.start_as_current_span("cache.lookup") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("model.target", target_model)
        cached = await get_cached_response(redis_client, cache_key)
        span.set_attribute("cache.hit", cached is not None)

    if cached is not None:
        elapsed_ns = time.perf_counter_ns() - start_ns
        latency_ms = round(elapsed_ns / 1_000_000, 2)
        cached_model = str(cached["model_used"])
        record_request(
            tenant_id=tenant_id,
            model=cached_model,
            cache_hit=True,
            status=status.HTTP_200_OK,
            latency_seconds=elapsed_ns / 1_000_000_000,
            estimated_cost_usd=0.0,
        )
        await db.record_audit_log(
            tenant_id=tenant_id,
            key_prefix=key_prefix,
            model=cached_model,
            cache_hit=True,
            pii_redacted=pii_redacted,
            pii_types=pii_types,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
            status_code=status.HTTP_200_OK,
        )
        return ChatCompletionResponse(
            content=str(cached["content"]),
            model_used=cached_model,
            cache_hit=True,
            pii_redacted=pii_redacted,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )

    reserved_cost = 0.0
    if monthly_budget_usd is not None:
        reserved_cost = estimate_precall_cost_usd(target_model, redacted_messages)
        budget_ok, _ = await check_and_increment_budget(
            redis_client=redis_client,
            tenant_id=tenant_id,
            increment_usd=reserved_cost,
            monthly_budget_usd=monthly_budget_usd,
        )
        if not budget_ok:
            elapsed_ns = time.perf_counter_ns() - start_ns
            latency_ms = round(elapsed_ns / 1_000_000, 2)
            record_request(
                tenant_id=tenant_id,
                model=target_model,
                cache_hit=False,
                status=status.HTTP_402_PAYMENT_REQUIRED,
                latency_seconds=elapsed_ns / 1_000_000_000,
            )
            await db.record_audit_log(
                tenant_id=tenant_id,
                key_prefix=key_prefix,
                model=target_model,
                cache_hit=False,
                pii_redacted=pii_redacted,
                pii_types=pii_types,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
            )
            return JSONResponse(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                content={"detail": f"Monthly budget exceeded for tenant '{tenant_id}'."},
            )

    with tracer.start_as_current_span("llm.generate") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("llm.model_requested", target_model)
        try:
            result = await llm_client.generate(
                model=target_model,
                messages=redacted_messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            )
        except genai_errors.APIError as exc:
            span.record_exception(exc)
            logger.error("Gemini API error: status=%s message=%s", exc.code, exc.message)
            if monthly_budget_usd is not None and reserved_cost > 0.0:
                await adjust_budget_spend(
                    redis_client=redis_client,
                    tenant_id=tenant_id,
                    delta_usd=-reserved_cost,
                )
            elapsed_ns = time.perf_counter_ns() - start_ns
            latency_ms = round(elapsed_ns / 1_000_000, 2)
            record_request(
                tenant_id=tenant_id,
                model=target_model,
                cache_hit=False,
                status=status.HTTP_502_BAD_GATEWAY,
                latency_seconds=elapsed_ns / 1_000_000_000,
            )
            await db.record_audit_log(
                tenant_id=tenant_id,
                key_prefix=key_prefix,
                model=target_model,
                cache_hit=False,
                pii_redacted=pii_redacted,
                pii_types=pii_types,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                status_code=status.HTTP_502_BAD_GATEWAY,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Upstream LLM provider error (status={exc.code}).",
            ) from exc

        span.set_attribute("llm.model_used", result.model_used)
        span.set_attribute("llm.estimated_cost_usd", result.estimated_cost_usd)

    if monthly_budget_usd is not None:
        await adjust_budget_spend(
            redis_client=redis_client,
            tenant_id=tenant_id,
            delta_usd=result.estimated_cost_usd - reserved_cost,
        )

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

    elapsed_ns = time.perf_counter_ns() - start_ns
    latency_ms = round(elapsed_ns / 1_000_000, 2)
    record_request(
        tenant_id=tenant_id,
        model=result.model_used,
        cache_hit=False,
        status=status.HTTP_200_OK,
        latency_seconds=elapsed_ns / 1_000_000_000,
        estimated_cost_usd=result.estimated_cost_usd,
    )
    await db.record_audit_log(
        tenant_id=tenant_id,
        key_prefix=key_prefix,
        model=result.model_used,
        cache_hit=False,
        pii_redacted=pii_redacted,
        pii_types=pii_types,
        latency_ms=latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
        status_code=status.HTTP_200_OK,
    )
    return ChatCompletionResponse(
        content=result.content,
        model_used=result.model_used,
        cache_hit=False,
        pii_redacted=pii_redacted,
        latency_ms=latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
    )
