"""LLM Gateway with Smart Fallbacks.

One proxy every LLM call runs through:
- per-team API keys, rate limits (token bucket / Redis) and budgets
- automatic provider failover: OpenAI -> Anthropic -> Ollama -> mock
- Prometheus metrics at /metrics, usage per team at /v1/usage

Run:  uvicorn app.main:app --reload
Demo key: demo-key-123  (team "demo", 60 req/min, $5 budget)
"""
import hmac
import json
import os
import threading
import time
from collections import Counter
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .limiter import TeamGuard
from .providers import ProviderError, provider_chain

app = FastAPI(title="LLM Gateway", version="1.0.0")


def _load_teams():
    default = {"demo-key-123": {"name": "demo", "rpm": 60, "budget_usd": 5.0}}
    raw = os.getenv("TEAMS_JSON")
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"TEAMS_JSON is not valid JSON: {e}") from None


try:
    guard = TeamGuard(_load_teams())
except ValueError as e:
    raise RuntimeError(str(e)) from None

# --- Prometheus-style counters (swap for prometheus_client in prod) ---
metrics = Counter()
latency_sum = Counter()
_metrics_lock = threading.Lock()


def _inc(key, amount=1):
    with _metrics_lock:
        metrics[key] += amount


def _escape_label(value):
    return (str(value).replace("\\", "\\\\")
            .replace('"', '\\"').replace("\n", "\\n"))


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=50)
    model: str | None = Field(default=None, max_length=100)
    max_tokens: int = Field(default=512, ge=1, le=8192)

    @field_validator("model")
    @classmethod
    def _blank_model_is_none(cls, value):
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @model_validator(mode="after")
    def _total_size_cap(self):
        if sum(len(m.content) for m in self.messages) > 100_000:
            raise ValueError("messages total content exceeds 100000 characters")
        if not any(m.role == "user" for m in self.messages):
            raise ValueError("at least one message must have role 'user'")
        return self


def _auth(api_key):
    team = guard.team_for_key(api_key or "")
    if not team:
        raise HTTPException(401, "Invalid or missing X-API-Key")
    return team


@app.get("/health")
def health():
    return {"status": "ok", "providers": [p.name for p in provider_chain()]}


@app.post("/v1/chat")
async def chat(req: ChatRequest, x_api_key: str | None = Header(default=None)):
    team = _auth(x_api_key)
    chain = provider_chain()
    messages = [m.model_dump() for m in req.messages]

    # Conservative worst-case cost so one request cannot blow the cap.
    prompt_tokens = max(1, sum(len(m["content"]) for m in messages) // 4)
    worst_cost = max((p.cost_per_1k for p in chain), default=0.0)
    estimated_cost = (prompt_tokens + req.max_tokens) / 1000 * worst_cost
    if not guard.check_budget(team, estimated_cost):
        _inc("budget_rejected_total")
        raise HTTPException(402, f"Monthly budget exhausted for team {team['name']}")
    if not guard.check_rate(team):
        _inc("rate_limited_total")
        raise HTTPException(429, "Rate limit exceeded, retry shortly")

    attempts = []
    for provider in chain:
        start = time.monotonic()
        try:
            result = await provider.chat(messages, req.model, req.max_tokens)
        except ProviderError as e:
            attempts.append({"provider": provider.name, "error": str(e)})
            _inc(f'provider_failures_total{{provider="{_escape_label(provider.name)}"}}')
            continue  # <-- smart fallback: try next provider
        except Exception:
            # A buggy/malformed provider must never 500 the gateway.
            attempts.append({"provider": provider.name,
                             "error": "upstream provider error"})
            _inc(f'provider_failures_total{{provider="{_escape_label(provider.name)}"}}')
            continue
        elapsed = time.monotonic() - start
        total_tokens = result["prompt_tokens"] + result["completion_tokens"]
        cost = total_tokens / 1000 * provider.cost_per_1k
        guard.record(team, cost)
        _inc(f'requests_total{{provider="{_escape_label(provider.name)}",'
             f'team="{_escape_label(team["name"])}"}}')
        with _metrics_lock:
            latency_sum[provider.name] += elapsed
        return {
            "provider": provider.name,
            "model": result["model"],
            "text": result["text"],
            "usage": {"prompt_tokens": result["prompt_tokens"],
                      "completion_tokens": result["completion_tokens"],
                      "cost_usd": round(cost, 6)},
            "fallback_attempts": attempts,
            "latency_ms": round(elapsed * 1000, 1),
        }
    guard.refund_rate(team)  # client got nothing; don't burn their quota
    raise HTTPException(502, {"error": "All providers failed", "attempts": attempts})


@app.get("/v1/usage")
def usage(x_api_key: str | None = Header(default=None)):
    return guard.usage(_auth(x_api_key))


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics(x_metrics_token: str | None = Header(default=None)):
    # Optional protection: set METRICS_TOKEN to require this header.
    expected = os.getenv("METRICS_TOKEN")
    if expected and not hmac.compare_digest(x_metrics_token or "", expected):
        raise HTTPException(401, "Invalid or missing X-Metrics-Token")
    with _metrics_lock:
        snapshot = dict(metrics)
        latency = dict(latency_sum)
    families = {
        "requests_total": "Requests by provider/team",
        "provider_failures_total": "Provider failures by provider",
        "rate_limited_total": "Requests rejected by rate limiting",
        "budget_rejected_total": "Requests rejected by budget",
    }
    lines = []
    for family, help_text in families.items():
        lines.append(f"# HELP llm_gateway_{family} {help_text}")
        lines.append(f"# TYPE llm_gateway_{family} counter")
        for key, value in sorted(snapshot.items()):
            if key == family or key.startswith(family + "{"):
                lines.append(f"llm_gateway_{key} {value}")
    lines.append("# HELP llm_gateway_latency_seconds_sum Provider latency sum")
    lines.append("# TYPE llm_gateway_latency_seconds_sum counter")
    for provider, total in sorted(latency.items()):
        lines.append(f'llm_gateway_latency_seconds_sum'
                     f'{{provider="{_escape_label(provider)}"}} {total:.3f}')
    return "\n".join(lines) + "\n"
