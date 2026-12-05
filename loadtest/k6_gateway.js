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
const TENANTS = (__ENV.TENANTS || "acme-corp,globex,initech").split(",");
const VIRTUAL_KEY = __ENV.VIRTUAL_KEY || "";

function buildHeaders(tenantId) {
  const headers = { "Content-Type": "application/json" };
  if (VIRTUAL_KEY) {
    headers["Authorization"] = `Bearer ${VIRTUAL_KEY}`;
  } else {
    headers["X-Tenant-ID"] = tenantId;
  }
  return headers;
}

export default function () {
  const tenantId = TENANTS[__VU % TENANTS.length];
  const headers = buildHeaders(tenantId);
  const roll = Math.random();

  if (roll < 0.4) {
    // 40%: Deterministic prompt to exercise Redis cache hits
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        model: "gemini-2.5-flash",
        messages: [{ role: "user", content: "Explain Kubernetes HPA CPU scaling in one sentence." }],
      }),
      { headers, tags: { scenario: "cache_hit" } }
    );
    check(res, {
      "cache_hit status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else if (roll < 0.7) {
    // 30%: Unique prompt with PII to exercise guardrail redaction + cache miss
    const uniqueId = `${__VU}-${__ITER}-${Date.now()}`;
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        model: "gemini-2.5-flash",
        messages: [
          {
            role: "user",
            content: `Triage incident ${uniqueId} for oncall-${__VU}@example.com with token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456.`,
          },
        ],
      }),
      { headers, tags: { scenario: "pii_miss" } }
    );
    check(res, {
      "pii_miss status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else if (roll < 0.9) {
    // 20%: Unique non-PII cache miss
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        model: "gemini-2.5-flash",
        messages: [
          {
            role: "user",
            content: `Summarize pod latency spike #${__VU}-${__ITER}.`,
          },
        ],
      }),
      { headers, tags: { scenario: "cache_miss" } }
    );
    check(res, {
      "cache_miss status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    });
  } else {
    // 10%: OpenAI-compatible SSE streaming request
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        model: "gemini-2.5-flash",
        stream: true,
        messages: [
          {
            role: "user",
            content: `Stream remediation steps for alert #${__VU}-${__ITER}.`,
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
