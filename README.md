# Enterprise LLM Gateway & Guardrail Proxy

[![CI](https://github.com/ashutosh1311969-sketch/llm-guardrail-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/ashutosh1311969-sketch/llm-guardrail-gateway/actions/workflows/ci.yml)

Production-grade OpenAI-compatible LLM gateway built with **Python 3.12**, **FastAPI**, **Google Gemini (`google-genai`)**, **Redis**, **Prometheus**, **OpenTelemetry**, and **Kubernetes/Helm**.

## Architecture

```mermaid
flowchart LR
    Client["Client (Bearer gw_live_... or X-Tenant-ID)"] --> Gateway["FastAPI Gateway (:8000)"]
    Gateway --> Auth["Virtual Key Auth & Audit Store (SQLite)"]
    Auth --> RateLimit["Redis Sliding-Window Rate Limiter"]
    RateLimit -- "429 Too Many Requests" --> Client
    RateLimit -- "Allowed" --> Guardrail["PII & Secret Redaction Guardrail"]
    Guardrail --> Cache["Redis SHA-256 Response Cache"]
    Cache -- "Cache Hit (0 USD)" --> Client
    Cache -- "Cache Miss" --> Budget["Redis Lua Monthly Budget (402)"]
    Budget -- "Allowed" --> CB["Redis Circuit Breaker (CLOSED/OPEN/HALF-OPEN)"]
    CB --> Gemini["Google Gemini (Primary -> Fallback / SSE Stream)"]
    Gemini --> Gateway
    Gateway --> Metrics["GET /metrics (Prometheus)"]
    Gateway --> OTel["OpenTelemetry OTLP Traces"]
    Admin["Control Plane UI (/dashboard)"] --> Gateway
```

### Core Capabilities

1. **Per-Tenant Rate Limiting (`app/cache.py`)**: Sliding-window rate limiter in Redis (`ZSET`) keyed by `X-Tenant-ID`. Returns `429 Too Many Requests` with a `Retry-After` header when exceeded.
2. **PII & Secret Redaction Guardrail (`app/guardrails.py`)**: Scans outbound messages before any prompt leaves the gateway and replaces sensitive patterns with `[REDACTED_<TYPE>]`:
   - Emails (`[REDACTED_EMAIL]`)
   - Phone numbers (`[REDACTED_PHONE]`)
   - Luhn-validated credit card numbers (`[REDACTED_CREDIT_CARD]`)
   - AWS access keys (`[REDACTED_AWS_KEY]`)
   - GitHub PATs (`github_pat_...`, `ghp_...`, etc. -> `[REDACTED_GITHUB_TOKEN]`)
   - Generic Bearer tokens (`[REDACTED_BEARER_TOKEN]`)
3. **Response Caching (`app/cache.py`)**: Deterministic SHA-256 cache key over `(model, redacted_messages)` stored in Redis with configurable `CACHE_TTL_SECONDS` (default `300s`).
4. **Gemini Provider & Automatic Fallback (`app/llm.py`)**: Calls `PRIMARY_MODEL` (`gemini-2.5-flash`) via `google-genai` async client and automatically fails over to `FALLBACK_MODEL` (`gemini-2.5-flash-lite`) on `429` or `5xx` errors.
5. **Prometheus FinOps & Guardrail Metrics (`app/metrics.py` + `GET /metrics`)**: Exposes per-tenant request volume, PII redactions, estimated USD spend, latency histograms, and rate-limit rejections.
6. **OpenTelemetry Distributed Tracing (`app/telemetry.py`)**: Instruments FastAPI and traces each request across `guardrail.redact_pii`, `cache.lookup`, and `llm.generate`, exporting via OTLP/HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured.

## FinOps & Guardrail Metrics

| Metric Name | Type | Labels | Description |
| :--- | :--- | :--- | :--- |
| `llm_gateway_requests_total` | Counter | `tenant_id`, `model`, `cache_hit`, `status` | Total requests processed by the gateway |
| `llm_gateway_pii_redactions_total` | Counter | `tenant_id`, `pii_type` | PII and secret items redacted from outbound prompts |
| `llm_gateway_estimated_cost_usd_total` | Counter | `tenant_id`, `model` | Cumulative estimated upstream LLM cost in USD |
| `llm_gateway_request_latency_seconds` | Histogram | `model`, `cache_hit` | End-to-end gateway request latency in seconds |
| `llm_gateway_rate_limit_exceeded_total` | Counter | `tenant_id` | Requests rejected by per-tenant rate limiting |

## Local Setup

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env

uv venv --python 3.12
uv pip install -e ".[dev]"

# Run tests & linter
.venv/bin/pytest -v
.venv/bin/ruff check app tests

# Start API locally (requires Redis on localhost:6379)
.venv/bin/uvicorn app.main:app --reload --port 8000
```

## Docker Compose

```bash
GEMINI_API_KEY=your-key docker-compose up --build
```

## Kubernetes & Helm Deployment

The chart under `helm/llm-gateway/` deploys:
- Gateway `Deployment` (non-root user `10001`, read-only root filesystem, liveness/readiness probes on `/health`, resource requests/limits)
- `Secret` for `GEMINI_API_KEY` (or reference an existing secret via `secrets.existingSecret`)
- `HorizontalPodAutoscaler` (`2`–`6` replicas targeting `70%` CPU utilization)
- `redis:7-alpine` `Deployment` and `Service`
- `ServiceMonitor` and Prometheus scrape annotations for `GET /metrics`

```bash
# Lint the chart
helm lint helm/llm-gateway

# Install or upgrade release
helm upgrade --install llm-gateway ./helm/llm-gateway \
  --namespace llm-gateway --create-namespace \
  --set secrets.geminiApiKey="your-gemini-api-key"

# Optional: enable OpenTelemetry OTLP export
helm upgrade --install llm-gateway ./helm/llm-gateway \
  --namespace llm-gateway \
  --set secrets.geminiApiKey="your-gemini-api-key" \
  --set config.otelExporterOtlpEndpoint="http://otel-collector.monitoring:4318/v1/traces"
```

## Example Request

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme-corp" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [{"role": "user", "content": "Email alice@example.com about pod status"}]
  }'

# Scrape Prometheus metrics
curl http://localhost:8000/metrics
```

## Control Plane Dashboard & FinOps Export

![Control Plane Dashboard](docs/dashboard.png)

Open the zero-build-step Control Plane & Observability Dashboard at `http://localhost:8000/dashboard`:

1. Click **API Key** in the top bar (or use the startup prompt) and enter your `ADMIN_API_KEY` (stored in browser `sessionStorage`).
2. Monitor live **KPI cards** (Total Requests, Total Spend, Cache Hit Rate & Savings, PII Redactions), **Chart.js** visualizations, and **Circuit Breaker** health (`GET /admin/health/circuits`).
3. Create or revoke tenant **Virtual Keys** (`POST /admin/keys`, `DELETE /admin/keys/{id}`) with per-key monthly USD budgets and RPM limits.
4. Search/filter **Audit Logs** (by tenant, model, cache status, PII status, HTTP status) and download compliance reports via **Export CSV** / **Export JSON** (`GET /admin/reports/export?format=csv|json`).

## Load Testing (k6)

Benchmark multi-tenant cache hits, PII redactions, cache misses, SSE streaming, and Kubernetes HPA autoscaling with [loadtest/k6_gateway.js](loadtest/k6_gateway.js):

```bash
# Run against local gateway (X-Tenant-ID mode)
k6 run loadtest/k6_gateway.js

# Run against Kubernetes Ingress/Service using a Virtual Key
k6 run -e BASE_URL=http://localhost:8000 -e VIRTUAL_KEY=gw_live_... loadtest/k6_gateway.js
```

## Benchmark Results

Verified on local Kubernetes (2 gateway replicas + `redis:7-alpine`) using `k6` (`loadtest/k6_gateway.js`, 80 max VUs over 2m30s, mixed cache/PII/SSE/miss workload):

| Metric | Observed Result | SLO / Target |
| :--- | :--- | :--- |
| **Total Requests** | `21,917` (`140.4 req/s`) | — |
| **p95 Latency** | `14.29 ms` (`4.39 ms` median) | `< 2500 ms` |
| **Check Success Rate** | `99.86%` (`0.13%` failure rate) | `http_req_failed < 5%` |
| **Kubernetes Pod Footprint** | `2` gateway replicas (`~77 Mi` RAM / pod) | `2–6` HPA replicas |
| **HPA CPU Scaling** | `1%` -> `74%` under peak load (`metrics-server`) | `70%` CPU target |
