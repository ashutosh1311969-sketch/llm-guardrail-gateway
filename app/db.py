"""Async SQLite store for virtual API keys and governance audit logs."""

import contextlib
import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiosqlite


def resolve_sqlite_path(database_url: str) -> str:
    """Convert a SQLAlchemy-style SQLite URL or file path into an aiosqlite path."""
    url = database_url.strip()
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if url.startswith(prefix):
            return url[len(prefix) :]
    return url


def hash_virtual_key(raw_key: str) -> str:
    """Return SHA-256 hex digest of a raw virtual API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_virtual_key() -> tuple[str, str, str]:
    """Generate a new virtual API key, returning ``(raw_key, key_hash, key_prefix)``."""
    raw_key = f"gw_live_{secrets.token_urlsafe(24)}"
    return raw_key, hash_virtual_key(raw_key), raw_key[:14]


@dataclass(frozen=True, slots=True)
class VirtualKeyRecord:
    """Stored virtual API key record."""

    id: str
    key_hash: str
    key_prefix: str
    tenant_id: str
    monthly_budget_usd: float
    rpm_limit: int
    is_active: bool
    created_at: str


class GovernanceDB:
    """Async SQLite repository for virtual keys and audit logs."""

    def __init__(self, database_url: str) -> None:
        self._db_path = resolve_sqlite_path(database_url)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Open the SQLite connection and ensure schema tables exist."""
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._init_schema()

    async def close(self) -> None:
        """Close the SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("GovernanceDB is not connected.")
        return self._conn

    async def _init_schema(self) -> None:
        conn = self._require_conn()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS virtual_keys (
                id TEXT PRIMARY KEY,
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                monthly_budget_usd REAL NOT NULL,
                rpm_limit INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_virtual_keys_tenant
                ON virtual_keys (tenant_id);

            CREATE TABLE IF NOT EXISTS audit_logs (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                key_prefix TEXT,
                model TEXT NOT NULL,
                cache_hit INTEGER NOT NULL,
                pii_redacted INTEGER NOT NULL,
                pii_types TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                status_code INTEGER NOT NULL,
                failover_used INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_ts
                ON audit_logs (tenant_id, timestamp DESC);
            """
        )
        with contextlib.suppress(aiosqlite.OperationalError):
            await conn.execute(
                "ALTER TABLE audit_logs ADD COLUMN failover_used INTEGER NOT NULL DEFAULT 0"
            )
        await conn.commit()

    async def create_virtual_key(
        self,
        *,
        tenant_id: str,
        monthly_budget_usd: float,
        rpm_limit: int,
    ) -> tuple[VirtualKeyRecord, str]:
        """Create and persist a new virtual API key, returning ``(record, raw_key)``."""
        conn = self._require_conn()
        key_id = str(uuid4())
        raw_key, key_hash, key_prefix = generate_virtual_key()
        created_at = datetime.now(UTC).isoformat()

        await conn.execute(
            """
            INSERT INTO virtual_keys (
                id, key_hash, key_prefix, tenant_id,
                monthly_budget_usd, rpm_limit, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (key_id, key_hash, key_prefix, tenant_id, monthly_budget_usd, rpm_limit, created_at),
        )
        await conn.commit()

        record = VirtualKeyRecord(
            id=key_id,
            key_hash=key_hash,
            key_prefix=key_prefix,
            tenant_id=tenant_id,
            monthly_budget_usd=monthly_budget_usd,
            rpm_limit=rpm_limit,
            is_active=True,
            created_at=created_at,
        )
        return record, raw_key

    async def get_virtual_key_by_raw(self, raw_key: str) -> VirtualKeyRecord | None:
        """Look up a virtual key record by its raw secret string."""
        conn = self._require_conn()
        key_hash = hash_virtual_key(raw_key)
        async with conn.execute(
            """
            SELECT id, key_hash, key_prefix, tenant_id,
                   monthly_budget_usd, rpm_limit, is_active, created_at
            FROM virtual_keys
            WHERE key_hash = ?
            """,
            (key_hash,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return None
        return VirtualKeyRecord(
            id=str(row["id"]),
            key_hash=str(row["key_hash"]),
            key_prefix=str(row["key_prefix"]),
            tenant_id=str(row["tenant_id"]),
            monthly_budget_usd=float(row["monthly_budget_usd"]),
            rpm_limit=int(row["rpm_limit"]),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
        )

    async def list_virtual_keys(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """List virtual keys without exposing key hashes."""
        conn = self._require_conn()
        if tenant_id:
            query = """
                SELECT id, key_prefix, tenant_id, monthly_budget_usd,
                       rpm_limit, is_active, created_at
                FROM virtual_keys
                WHERE tenant_id = ?
                ORDER BY created_at DESC
            """
            params: tuple[Any, ...] = (tenant_id,)
        else:
            query = """
                SELECT id, key_prefix, tenant_id, monthly_budget_usd,
                       rpm_limit, is_active, created_at
                FROM virtual_keys
                ORDER BY created_at DESC
            """
            params = ()

        async with conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()

        return [
            {
                "id": str(row["id"]),
                "key_prefix": str(row["key_prefix"]),
                "tenant_id": str(row["tenant_id"]),
                "monthly_budget_usd": float(row["monthly_budget_usd"]),
                "rpm_limit": int(row["rpm_limit"]),
                "is_active": bool(row["is_active"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    async def revoke_virtual_key(self, key_id: str) -> bool:
        """Deactivate a virtual key by ID. Returns True if a key was updated."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "UPDATE virtual_keys SET is_active = 0 WHERE id = ?",
            (key_id,),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def record_audit_log(
        self,
        *,
        tenant_id: str,
        key_prefix: str | None,
        model: str,
        cache_hit: bool,
        pii_redacted: bool,
        pii_types: list[str],
        latency_ms: float,
        estimated_cost_usd: float,
        status_code: int,
        failover_used: bool = False,
    ) -> str:
        """Persist an immutable audit log entry for a gateway request."""
        conn = self._require_conn()
        log_id = str(uuid4())
        timestamp = datetime.now(UTC).isoformat()

        await conn.execute(
            """
            INSERT INTO audit_logs (
                id, timestamp, tenant_id, key_prefix, model,
                cache_hit, pii_redacted, pii_types,
                latency_ms, estimated_cost_usd, status_code, failover_used
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                timestamp,
                tenant_id,
                key_prefix,
                model,
                int(cache_hit),
                int(pii_redacted),
                json.dumps(sorted(set(pii_types))),
                latency_ms,
                estimated_cost_usd,
                status_code,
                int(failover_used),
            ),
        )
        await conn.commit()
        return log_id

    async def list_audit_logs(
        self,
        *,
        tenant_id: str | None = None,
        status_code: int | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated audit log entries and total matching count."""
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []

        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if status_code is not None:
            clauses.append("status_code = ?")
            params.append(status_code)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        async with conn.execute(
            f"SELECT COUNT(*) AS cnt FROM audit_logs {where_sql}",
            tuple(params),
        ) as count_cursor:
            count_row = await count_cursor.fetchone()
            total = int(count_row["cnt"]) if count_row else 0

        async with conn.execute(
            f"""
            SELECT id, timestamp, tenant_id, key_prefix, model,
                   cache_hit, pii_redacted, pii_types,
                   latency_ms, estimated_cost_usd, status_code, failover_used
            FROM audit_logs
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
            """,
            (*params, limit, offset),
        ) as cursor:
            rows = await cursor.fetchall()

        items = [
            {
                "id": str(row["id"]),
                "timestamp": str(row["timestamp"]),
                "tenant_id": str(row["tenant_id"]),
                "key_prefix": row["key_prefix"],
                "model": str(row["model"]),
                "cache_hit": bool(row["cache_hit"]),
                "pii_redacted": bool(row["pii_redacted"]),
                "pii_types": json.loads(str(row["pii_types"])),
                "latency_ms": float(row["latency_ms"]),
                "estimated_cost_usd": float(row["estimated_cost_usd"]),
                "status_code": int(row["status_code"]),
                "failover_used": bool(row["failover_used"]),
            }
            for row in rows
        ]
        return items, total

    async def get_summary_report(self) -> list[dict[str, Any]]:
        """Aggregate spend, cache savings, and PII redactions by tenant."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT
                tenant_id,
                COUNT(*) AS total_requests,
                SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END) AS cache_hits,
                SUM(CASE WHEN pii_redacted = 1 THEN 1 ELSE 0 END) AS pii_redactions,
                SUM(estimated_cost_usd) AS total_spend_usd,
                AVG(
                    CASE WHEN cache_hit = 0 AND status_code = 200 AND estimated_cost_usd > 0
                    THEN estimated_cost_usd ELSE NULL END
                ) AS avg_miss_cost_usd
            FROM audit_logs
            GROUP BY tenant_id
            ORDER BY total_spend_usd DESC, tenant_id ASC
            """
        ) as cursor:
            rows = await cursor.fetchall()

        summary: list[dict[str, Any]] = []
        for row in rows:
            cache_hits = int(row["cache_hits"] or 0)
            avg_miss = float(row["avg_miss_cost_usd"] or 0.0)
            estimated_savings = round(cache_hits * avg_miss, 8)
            summary.append(
                {
                    "tenant_id": str(row["tenant_id"]),
                    "total_requests": int(row["total_requests"] or 0),
                    "cache_hits": cache_hits,
                    "pii_redactions": int(row["pii_redactions"] or 0),
                    "total_spend_usd": round(float(row["total_spend_usd"] or 0.0), 8),
                    "estimated_cache_savings_usd": estimated_savings,
                }
            )
        return summary
