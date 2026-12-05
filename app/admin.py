"""Admin API router for virtual key management, audit logs, and FinOps reports."""

import csv
import io
import json
import secrets
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from redis.asyncio import Redis

from app.circuit_breaker import CircuitBreaker
from app.config import Settings, get_settings
from app.db import GovernanceDB
from app.deps import get_db, get_redis
from app.schemas import (
    AuditLogEntry,
    AuditLogListResponse,
    CircuitsHealthResponse,
    CircuitStatusEntry,
    CreateVirtualKeyRequest,
    CreateVirtualKeyResponse,
    SummaryReportResponse,
    TenantSummaryReport,
    VirtualKeyResponse,
)

router = APIRouter(prefix="/admin", tags=["admin"])


def require_admin_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> None:
    """Verify the caller supplied a valid ADMIN_API_KEY."""
    expected = settings.admin_api_key
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin API key is not configured.",
        )

    candidate = x_admin_key
    if candidate is None and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not candidate or not secrets.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin API key.",
        )


@router.post(
    "/keys",
    response_model=CreateVirtualKeyResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin_key)],
)
async def create_key(
    payload: CreateVirtualKeyRequest,
    db: Annotated[GovernanceDB, Depends(get_db)],
) -> CreateVirtualKeyResponse:
    """Create a new virtual API key for a tenant."""
    record, raw_key = await db.create_virtual_key(
        tenant_id=payload.tenant_id,
        monthly_budget_usd=payload.monthly_budget_usd,
        rpm_limit=payload.rpm_limit,
    )
    return CreateVirtualKeyResponse(
        id=record.id,
        key_prefix=record.key_prefix,
        tenant_id=record.tenant_id,
        monthly_budget_usd=record.monthly_budget_usd,
        rpm_limit=record.rpm_limit,
        is_active=record.is_active,
        created_at=record.created_at,
        api_key=raw_key,
    )


@router.get(
    "/keys",
    response_model=list[VirtualKeyResponse],
    dependencies=[Depends(require_admin_key)],
)
async def list_keys(
    db: Annotated[GovernanceDB, Depends(get_db)],
    tenant_id: str | None = None,
) -> list[VirtualKeyResponse]:
    """List virtual keys, optionally filtered by tenant_id."""
    rows = await db.list_virtual_keys(tenant_id=tenant_id)
    return [VirtualKeyResponse(**row) for row in rows]


@router.delete(
    "/keys/{key_id}",
    dependencies=[Depends(require_admin_key)],
)
async def revoke_key(
    key_id: str,
    db: Annotated[GovernanceDB, Depends(get_db)],
) -> dict[str, str]:
    """Revoke (deactivate) a virtual API key by ID."""
    revoked = await db.revoke_virtual_key(key_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual key '{key_id}' not found.",
        )
    return {"status": "revoked", "id": key_id}


@router.get(
    "/audit-logs",
    response_model=AuditLogListResponse,
    dependencies=[Depends(require_admin_key)],
)
async def get_audit_logs(
    db: Annotated[GovernanceDB, Depends(get_db)],
    tenant_id: str | None = None,
    status_code: int | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> AuditLogListResponse:
    """List immutable audit log entries with pagination and optional filters."""
    items, total = await db.list_audit_logs(
        tenant_id=tenant_id,
        status_code=status_code,
        limit=limit,
        offset=offset,
    )
    return AuditLogListResponse(
        items=[AuditLogEntry(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/reports/summary",
    response_model=SummaryReportResponse,
    dependencies=[Depends(require_admin_key)],
)
async def get_summary_report(
    db: Annotated[GovernanceDB, Depends(get_db)],
) -> SummaryReportResponse:
    """Return aggregated spend, cache savings, and PII redactions by tenant."""
    rows = await db.get_summary_report()
    return SummaryReportResponse(tenants=[TenantSummaryReport(**row) for row in rows])


@router.get(
    "/health/circuits",
    response_model=CircuitsHealthResponse,
    dependencies=[Depends(require_admin_key)],
)
async def get_circuits_health(
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[Redis, Depends(get_redis)],
) -> CircuitsHealthResponse:
    """Report current Circuit Breaker state for primary and fallback models."""
    breaker = CircuitBreaker(
        redis_client,
        failure_threshold=settings.circuit_failure_threshold,
        recovery_timeout_seconds=settings.circuit_recovery_timeout_seconds,
    )
    statuses = await breaker.get_all_statuses([settings.primary_model, settings.fallback_model])
    return CircuitsHealthResponse(
        circuits=[
            CircuitStatusEntry(
                model=s.model,
                state=s.state,
                state_code=s.state_code,
                failures=s.failures,
                opened_at=s.opened_at,
            )
            for s in statuses
        ]
    )


@router.get(
    "/reports/export",
    dependencies=[Depends(require_admin_key)],
)
async def export_reports(
    db: Annotated[GovernanceDB, Depends(get_db)],
    report_format: Literal["csv", "json"] = Query(default="csv", alias="format"),
    tenant_id: str | None = None,
) -> Response:
    """Export FinOps & compliance audit logs as downloadable CSV or JSON."""
    items, total = await db.list_audit_logs(
        tenant_id=tenant_id,
        limit=10_000,
        offset=0,
    )

    if report_format == "json":
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "tenant_id": tenant_id,
            "total": total,
            "items": items,
        }
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="llm-gateway-audit-report.json"'
            },
        )

    buf = io.StringIO()
    fieldnames = [
        "id",
        "timestamp",
        "tenant_id",
        "key_prefix",
        "model",
        "cache_hit",
        "pii_redacted",
        "pii_types",
        "latency_ms",
        "estimated_cost_usd",
        "status_code",
        "failover_used",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in items:
        writer.writerow(
            {
                **row,
                "pii_types": "|".join(row.get("pii_types", [])),
            }
        )

    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="llm-gateway-audit-report.csv"'
        },
    )
