# Enterprise LLM Gateway & Guardrail Proxy (Milestone 1)

Production-grade OpenAI-compatible LLM gateway built with **Python 3.12**, **FastAPI**, **Google Gemini (`google-genai`)**, and **Redis**.

## Architecture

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
5. **Telemetry Response (`app/schemas.py`)**: Returns `content`, `model_used`, `cache_hit`, `pii_redacted`, `latency_ms`, and `estimated_cost_usd`.

## Local Setup

```bash
cd llm-gateway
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
cd llm-gateway
GEMINI_API_KEY=your-key docker-compose up --build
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
```
