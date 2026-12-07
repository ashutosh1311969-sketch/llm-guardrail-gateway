import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  stages: [
    { duration: "30s", target: 10 },
    { duration: "1m", target: 40 },
    { duration: "30s", target: 80 },
    { duration: "30s", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.05"],
    http_req_duration: ["p(95)<2500"],
  },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const VIRTUAL_KEY = __ENV.VIRTUAL_KEY || "";

const CACHE_HIT_PROMPT = "Explain Kubernetes HPA CPU scaling in one sentence.";
const PII_CACHE_HIT_PROMPT =
  "Triage incident for oncall@example.com with token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456.";

// Treat HTTP 429 (expected per-tenant rate-limiting) as non-failure in k6 metrics.
http.setResponseCallback(http.expectedStatuses({ min: 200, max: 299 }, 429));

function buildHeaders(tenantId) {
  const headers = { "Content-Type": "application/json" };
  if (VIRTUAL_KEY) {
    headers["Authorization"] = `Bearer ${VIRTUAL_KEY}`;
  } else {
    // Use X-Tenant-ID so multi-replica pods without shared SQLite don't 401 on pod-local keys.
    headers["X-Tenant-ID"] = tenantId;
  }
  return headers;
}

export function setup() {
  // Pre-warm deterministic cache entries so the 80-VU ramp exercises gateway CPU & Redis.
  const headers = buildHeaders("tenant-warmup");
  for (const content of [CACHE_HIT_PROMPT, PII_CACHE_HIT_PROMPT]) {
    http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({ messages: [{ role: "user", content }] }),
      { headers }
    );
  }
}

export default function () {
  const tenantId = `tenant-vu-${__VU}`;
  const headers = buildHeaders(tenantId);
  const roll = Math.random();

  if (roll < 0.7) {
    // 70%: Redis cache hit
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        messages: [{ role: "user", content: CACHE_HIT_PROMPT }],
      }),
      { headers, tags: { scenario: "cache_hit" } }
    );
    check(res, {
      "cache_hit status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else if (roll < 0.95) {
    // 25%: PII regex redaction + Redis cache hit (CPU + guardrail benchmark without upstream quota burn)
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        messages: [{ role: "user", content: PII_CACHE_HIT_PROMPT }],
      }),
      { headers, tags: { scenario: "pii_redaction_hit" } }
    );
    check(res, {
      "pii_redaction_hit status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else if (roll < 0.98) {
    // 3%: Unique uncached prompt (live Gemini miss)
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        messages: [
          {
            role: "user",
            content: `Summarize pod latency spike #${__VU}-${__ITER} in five words.`,
          },
        ],
      }),
      { headers, tags: { scenario: "cache_miss" } }
    );
    check(res, {
      "cache_miss status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else {
    // 2%: OpenAI-compatible SSE streaming request
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        stream: true,
        messages: [
          {
            role: "user",
            content: `Stream remediation steps for alert #${__VU}-${__ITER} in five words.`,
          },
        ],
      }),
      { headers, tags: { scenario: "sse_stream" } }
    );
    check(res, {
      "sse_stream status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  }

  sleep(0.2);
}
