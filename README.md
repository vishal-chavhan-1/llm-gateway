# LLM Gateway with Smart Fallbacks

One proxy every LLM call runs through — with per-team budgets, rate
limits, and automatic provider failover.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![Redis](https://img.shields.io/badge/Redis-rate%20limiting-red)
![Prometheus](https://img.shields.io/badge/Prometheus-metrics-orange)

## Why

Teams calling OpenAI/Anthropic/Ollama directly from every service get
surprise bills, rate-limit outages, and no visibility. This gateway
puts one controlled door in front of all of them:

- **Smart fallbacks** — if OpenAI errors or is unconfigured, the
  request automatically retries Anthropic → Ollama (local) → mock,
  and the response reports every fallback attempt.
- **Per-team API keys** with token-bucket rate limits
  (in-memory, or Redis when `REDIS_URL` is set).
- **Per-team monthly budgets** — requests are rejected with `402`
  when spend plus a conservative worst-case estimate (prompt +
  `max_tokens` at the priciest provider in the chain) would exceed
  the cap. Spend resets each calendar month (UTC). With only free
  providers (mock/Ollama) nothing is spent, so budget never blocks.
- **Observability** — Prometheus metrics at `/metrics`
  (requests/failures by provider and team, latency), usage at
  `/v1/usage`, health at `/health`.
- **Runs with zero API keys** — the mock provider makes the whole
  flow demoable and testable offline.

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload

curl -X POST localhost:8000/v1/chat \
  -H "X-API-Key: demo-key-123" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello gateway"}]}'
```

Response includes the provider that answered, token usage, estimated
cost, latency, and any fallback attempts that happened first.

## Full stack (Redis + Prometheus + Grafana)

```bash
cp .env.example .env   # add your provider keys
docker compose up --build
# gateway :8000 · prometheus :9090 · grafana :3000
```

## Configuration

| Env var | Purpose |
|---|---|
| `PROVIDER_ORDER` | Failover order, e.g. `openai,anthropic,ollama,mock` |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Provider credentials (any non-empty string, e.g. `free`, for keyless providers) |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint (default `https://api.openai.com/v1`; see Free providers) |
| `OPENAI_MODEL` | Default model for the openai provider (default `gpt-4o-mini`) |
| `OLLAMA_BASE_URL` | Local model server |
| `REDIS_URL` | Shared rate limiting across instances |
| `TEAMS_JSON` | `{"api-key":{"name":"team-a","rpm":120,"budget_usd":50}}` |
| `METRICS_TOKEN` | Optional: require `X-Metrics-Token` header on `/metrics` (then Prometheus needs the same header configured) |

## Free providers (no credit card)

The `openai` provider speaks the OpenAI-compatible API, so any free
compatible provider works via `OPENAI_BASE_URL` — no code change:

| Provider | `OPENAI_BASE_URL` | Key | Model example |
|---|---|---|---|
| [Pollinations](https://pollinations.ai) | `https://text.pollinations.ai` | none — use `free` | `openai` |
| [OVHcloud AI Endpoints](https://www.ovhcloud.com/en/public-cloud/ai-endpoints/) | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | none — use `free` (anonymous, ~2 req/min/model) | `Qwen3.8-27B` |
| [Kilo Gateway](https://kilo.ai) | `https://api.kilo.ai/api/gateway` | none — use `free` | `kilo-auto/free` |
| [Groq](https://console.groq.com) | `https://api.groq.com/openai/v1` | free signup key | `llama-3.3-70b-versatile` |
| [OpenRouter](https://openrouter.ai) | `https://openrouter.ai/api/v1` | free signup key | any `:free` model |
| [Gemini AI Studio](https://aistudio.google.com) | `https://generativelanguage.googleapis.com/v1beta/openai/` | free signup key | `gemini-2.0-flash` |

Zero-signup demo with Pollinations (verified live):

```bash
OPENAI_BASE_URL=https://text.pollinations.ai OPENAI_API_KEY=free \
  OPENAI_MODEL=openai uvicorn app.main:app --reload
```

Honest note: free tiers are rate-limited and can be slow; Pollinations'
anonymous tier is for demos, not production traffic. For real use,
get a free Groq/OpenRouter/Gemini key or use a paid provider.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q   # 28 tests: auth, fallback, usage, metrics, rate limiting, budgets, validation, concurrency
```

## Architecture

```
client ──X-API-Key──▶ FastAPI gateway ──▶ budget check ──▶ rate limit
                            │
                            ├─▶ OpenAI ──fail──▶ Anthropic ──fail──▶ Ollama ──fail──▶ mock
                            │
                            └─▶ cost accounting · Prometheus /metrics · /v1/usage
```

## Roadmap

- [ ] Streaming responses (SSE) with mid-stream failover
- [ ] OpenTelemetry traces per request
- [ ] Response caching for identical prompts
- [ ] Admin dashboard for team budgets

## Request limits & notes

- `messages`: 1–50 items, each `content` up to 20,000 chars,
  100,000 chars total, at least one `user` message.
- `max_tokens`: 1–8192. Invalid requests return `422`, bad keys
  `401`, budget `402`, rate limit `429`, all providers down `502`
  (rate-limit token refunded, attempt errors are sanitised).
- Unknown/duplicate names in `PROVIDER_ORDER` are ignored; an
  empty/invalid order falls back to `mock` so the gateway still runs.
- Redis shares *rate limits* across instances; spend/budget tracking
  is in-memory per instance, so run one gateway instance for exact
  budgets until spend is moved to Redis/DB.
- Invalid `TEAMS_JSON` fails fast at boot with a clear error.
