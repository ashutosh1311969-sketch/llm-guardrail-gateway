"""FastAPI entrypoint for the Enterprise LLM Gateway & Guardrail Proxy."""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from google.genai import errors as genai_errors
from redis.asyncio import Redis, from_url
from redis.exceptions import RedisError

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
from app.circuit_breaker import CircuitBreaker
from app.config import Settings, get_settings
from app.db import GovernanceDB
from app.deps import get_db, get_llm_client, get_redis
from app.guardrails import StreamingPIIRedactor, redact_messages_with_counts
from app.llm import GeminiGatewayClient, estimate_cost_usd, is_retryable_status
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


_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


@app.get("/dashboard", tags=["observability"], include_in_schema=False)
async def dashboard() -> FileResponse:
    """Serve the zero-build-step Control Plane & Observability Dashboard."""
    return FileResponse(_DASHBOARD_PATH, media_type="text/html")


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

    if cached is not None and not payload.stream:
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
            failover_used=False,
        )
        return ChatCompletionResponse(
            content=str(cached["content"]),
            model_used=cached_model,
            cache_hit=True,
            pii_redacted=pii_redacted,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
            failover_used=False,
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
                failover_used=False,
            )
            return JSONResponse(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                content={"detail": f"Monthly budget exceeded for tenant '{tenant_id}'."},
            )

    breaker = CircuitBreaker(
        redis_client,
        failure_threshold=settings.circuit_failure_threshold,
        recovery_timeout_seconds=settings.circuit_recovery_timeout_seconds,
    )
    fallback_model = settings.fallback_model
    can_fallback = bool(fallback_model and fallback_model != target_model)
    primary_open = await breaker.is_open(target_model)

    if primary_open and can_fallback:
        effective_model = fallback_model
        failover_used = True
    else:
        effective_model = target_model
        failover_used = False

    if payload.stream:
        return await _handle_streaming_completion(
            payload=payload,
            redacted_messages=redacted_messages,
            tenant_id=tenant_id,
            key_prefix=key_prefix,
            target_model=target_model,
            effective_model=effective_model,
            fallback_model=fallback_model,
            can_fallback=can_fallback,
            failover_used=failover_used,
            input_pii_redacted=pii_redacted,
            input_pii_types=pii_types,
            monthly_budget_usd=monthly_budget_usd,
            reserved_cost=reserved_cost,
            start_ns=start_ns,
            redis_client=redis_client,
            llm_client=llm_client,
            db=db,
            breaker=breaker,
        )

    with tracer.start_as_current_span("llm.generate") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("llm.model_requested", target_model)
        try:
            result = await llm_client.generate_single(
                model=effective_model,
                messages=redacted_messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            )
            await breaker.record_success(effective_model)
        except genai_errors.APIError as exc:
            await breaker.record_failure(effective_model)
            if (
                not failover_used
                and can_fallback
                and is_retryable_status(exc.code)
                and not await breaker.is_open(fallback_model)
            ):
                logger.warning(
                    "Model %s failed (status=%s); failing over to %s",
                    effective_model,
                    exc.code,
                    fallback_model,
                )
                try:
                    result = await llm_client.generate_single(
                        model=fallback_model,
                        messages=redacted_messages,
                        temperature=payload.temperature,
                        max_tokens=payload.max_tokens,
                    )
                    await breaker.record_success(fallback_model)
                    failover_used = True
                except genai_errors.APIError as fb_exc:
                    await breaker.record_failure(fallback_model)
                    span.record_exception(fb_exc)
                    return await _handle_upstream_error(
                        exc=fb_exc,
                        tenant_id=tenant_id,
                        key_prefix=key_prefix,
                        model=fallback_model,
                        pii_redacted=pii_redacted,
                        pii_types=pii_types,
                        monthly_budget_usd=monthly_budget_usd,
                        reserved_cost=reserved_cost,
                        failover_used=True,
                        start_ns=start_ns,
                        redis_client=redis_client,
                        db=db,
                    )
            else:
                span.record_exception(exc)
                return await _handle_upstream_error(
                    exc=exc,
                    tenant_id=tenant_id,
                    key_prefix=key_prefix,
                    model=effective_model,
                    pii_redacted=pii_redacted,
                    pii_types=pii_types,
                    monthly_budget_usd=monthly_budget_usd,
                    reserved_cost=reserved_cost,
                    failover_used=failover_used,
                    start_ns=start_ns,
                    redis_client=redis_client,
                    db=db,
                )

        span.set_attribute("llm.model_used", result.model_used)
        span.set_attribute("llm.estimated_cost_usd", result.estimated_cost_usd)
        span.set_attribute("llm.failover_used", failover_used)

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
        failover_used=failover_used,
    )
    return ChatCompletionResponse(
        content=result.content,
        model_used=result.model_used,
        cache_hit=False,
        pii_redacted=pii_redacted,
        latency_ms=latency_ms,
        estimated_cost_usd=result.estimated_cost_usd,
        failover_used=failover_used,
    )


async def _handle_upstream_error(
    *,
    exc: genai_errors.APIError,
    tenant_id: str,
    key_prefix: str | None,
    model: str,
    pii_redacted: bool,
    pii_types: list[str],
    monthly_budget_usd: float | None,
    reserved_cost: float,
    failover_used: bool,
    start_ns: int,
    redis_client: Redis,
    db: GovernanceDB,
) -> Response:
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
        model=model,
        cache_hit=False,
        status=status.HTTP_502_BAD_GATEWAY,
        latency_seconds=elapsed_ns / 1_000_000_000,
    )
    await db.record_audit_log(
        tenant_id=tenant_id,
        key_prefix=key_prefix,
        model=model,
        cache_hit=False,
        pii_redacted=pii_redacted,
        pii_types=pii_types,
        latency_ms=latency_ms,
        estimated_cost_usd=0.0,
        status_code=status.HTTP_502_BAD_GATEWAY,
        failover_used=failover_used,
    )
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"Upstream LLM provider error (status={exc.code}).",
    ) from exc


async def _handle_streaming_completion(
    *,
    payload: ChatCompletionRequest,
    redacted_messages: list,
    tenant_id: str,
    key_prefix: str | None,
    target_model: str,
    effective_model: str,
    fallback_model: str,
    can_fallback: bool,
    failover_used: bool,
    input_pii_redacted: bool,
    input_pii_types: list[str],
    monthly_budget_usd: float | None,
    reserved_cost: float,
    start_ns: int,
    redis_client: Redis,
    llm_client: GeminiGatewayClient,
    db: GovernanceDB,
    breaker: CircuitBreaker,
) -> StreamingResponse:
    """Stream OpenAI-compatible SSE chunks with boundary-safe PII redaction and accounting."""
    completion_id = f"chatcmpl-{uuid4().hex[:12]}"

    async def event_generator() -> AsyncIterator[str]:
        nonlocal effective_model, failover_used
        redactor = StreamingPIIRedactor()
        total_chars = 0
        input_tokens = 0
        output_tokens = 0
        succeeded = False

        async def _consume_model(model_name: str) -> AsyncIterator[str]:
            nonlocal total_chars, input_tokens, output_tokens
            async for chunk in llm_client.generate_stream_single(
                model=model_name,
                messages=redacted_messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            ):
                if chunk.input_tokens > 0:
                    input_tokens = chunk.input_tokens
                if chunk.output_tokens > 0:
                    output_tokens = chunk.output_tokens
                if chunk.text:
                    total_chars += len(chunk.text)
                    safe_text = redactor.feed(chunk.text)
                    if safe_text:
                        sse_payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": safe_text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(sse_payload)}\n\n"

        try:
            try:
                async for sse_line in _consume_model(effective_model):
                    yield sse_line
                await breaker.record_success(effective_model)
                succeeded = True
            except genai_errors.APIError as exc:
                await breaker.record_failure(effective_model)
                if (
                    not failover_used
                    and can_fallback
                    and is_retryable_status(exc.code)
                    and not await breaker.is_open(fallback_model)
                ):
                    effective_model = fallback_model
                    failover_used = True
                    async for sse_line in _consume_model(fallback_model):
                        yield sse_line
                    await breaker.record_success(fallback_model)
                    succeeded = True
                else:
                    raise

            tail = redactor.flush()
            if tail:
                sse_tail = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "model": effective_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": tail},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(sse_tail)}\n\n"

            if input_tokens == 0:
                input_tokens = max(1, sum(len(m.content) for m in redacted_messages) // 4)
            if output_tokens == 0:
                output_tokens = max(1, total_chars // 4)
            estimated_cost = estimate_cost_usd(effective_model, input_tokens, output_tokens)

            all_pii_redacted = input_pii_redacted or redactor.redacted
            all_pii_types = sorted(set(input_pii_types) | set(redactor.counts.keys()))
            if redactor.counts:
                record_pii_redactions(tenant_id, redactor.counts)

            if monthly_budget_usd is not None:
                await adjust_budget_spend(
                    redis_client=redis_client,
                    tenant_id=tenant_id,
                    delta_usd=estimated_cost - reserved_cost,
                )

            elapsed_ns = time.perf_counter_ns() - start_ns
            latency_ms = round(elapsed_ns / 1_000_000, 2)
            record_request(
                tenant_id=tenant_id,
                model=effective_model,
                cache_hit=False,
                status=status.HTTP_200_OK,
                latency_seconds=elapsed_ns / 1_000_000_000,
                estimated_cost_usd=estimated_cost,
            )
            await db.record_audit_log(
                tenant_id=tenant_id,
                key_prefix=key_prefix,
                model=effective_model,
                cache_hit=False,
                pii_redacted=all_pii_redacted,
                pii_types=all_pii_types,
                latency_ms=latency_ms,
                estimated_cost_usd=estimated_cost,
                status_code=status.HTTP_200_OK,
                failover_used=failover_used,
            )

            stop_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "model": effective_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "estimated_cost_usd": estimated_cost,
                },
                "failover_used": failover_used,
                "pii_redacted": all_pii_redacted,
            }
            yield f"data: {json.dumps(stop_payload)}\n\n"
            yield "data: [DONE]\n\n"
        except genai_errors.APIError as exc:
            if not succeeded:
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
                    model=effective_model,
                    cache_hit=False,
                    status=status.HTTP_502_BAD_GATEWAY,
                    latency_seconds=elapsed_ns / 1_000_000_000,
                )
                await db.record_audit_log(
                    tenant_id=tenant_id,
                    key_prefix=key_prefix,
                    model=effective_model,
                    cache_hit=False,
                    pii_redacted=input_pii_redacted,
                    pii_types=input_pii_types,
                    latency_ms=latency_ms,
                    estimated_cost_usd=0.0,
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    failover_used=failover_used,
                )
                err_payload = {"error": {"message": f"Upstream error (status={exc.code})."}}
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
