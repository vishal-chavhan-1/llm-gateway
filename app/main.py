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
from fastapi.responses import HTMLResponse, PlainTextResponse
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



LANDING_HTML = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Gateway — Provider Failover &amp; Budgets</title>
<meta name="description" content="LLM Gateway by Vishal Chavhan — multi-provider failover, per-team API keys, budgets, Redis rate limits and Prometheus metrics. Live demo.">
<meta property="og:title" content="LLM Gateway — Provider Failover & Budgets">
<meta property="og:description" content="LLM Gateway by Vishal Chavhan — multi-provider failover, per-team API keys, budgets, Redis rate limits and Prometheus metrics. Live demo.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://llm-gateway.vishalchavhan.info/">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="LLM Gateway — Provider Failover & Budgets">
<meta name="twitter:description" content="LLM Gateway by Vishal Chavhan — multi-provider failover, per-team API keys, budgets, Redis rate limits and Prometheus metrics. Live demo."><style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf3;line-height:1.6}
.wrap{max-width:880px;margin:0 auto;padding:48px 20px 64px}
.badge{display:inline-block;padding:4px 12px;border:1px solid #2b3a52;border-radius:999px;color:#7ee0c3;font-size:13px;background:#101a2a}
h1{font-size:clamp(32px,6vw,52px);line-height:1.1;margin:18px 0 12px;letter-spacing:-.02em}
.sub{color:#9fb0c3;font-size:18px;max-width:680px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:28px 0}
.card{background:#111827;border:1px solid #22314a;border-radius:16px;padding:18px}
.card b{color:#fff}.card p{color:#9fb0c3;margin:6px 0 0;font-size:15px}
.demo{background:#0f1726;border:1px solid #22314a;border-radius:20px;padding:22px;margin-top:10px}
label{font-weight:600;display:block;margin-bottom:8px}
.row{display:flex;gap:10px;flex-wrap:wrap}
input{flex:1;min-width:220px;background:#0b1220;border:1px solid #2b3a52;color:#fff;border-radius:12px;padding:14px 16px;font-size:16px;outline:none}
input:focus{border-color:#2dd4bf}
button{background:#14b8a6;color:#04211d;border:0;border-radius:12px;padding:14px 24px;font-size:16px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 4px}
.chip{background:#16233a;color:#bcd0e8;border:1px solid #2b3a52;padding:8px 14px;border-radius:999px;font-size:14px;font-weight:500}
.chip:hover{border-color:#2dd4bf;color:#fff}
.out{margin-top:18px;display:none}
.answer{background:#0b1220;border:1px solid #22314a;border-left:4px solid #2dd4bf;border-radius:12px;padding:16px 18px;white-space:pre-wrap}
.meta{color:#7d90aa;font-size:13px;margin-top:10px}
.src{background:#0b1220;border:1px solid #1e2c44;border-radius:12px;padding:12px 16px;margin-top:10px}
.src b{color:#7ee0c3}.src p{color:#9fb0c3;margin:4px 0 0;font-size:14px}
.err{border-left-color:#f87171!important}
.links{margin-top:28px;display:flex;gap:18px;flex-wrap:wrap}
a{color:#5eead4;text-decoration:none}a:hover{text-decoration:underline}
footer{color:#64748b;margin-top:36px;font-size:14px}
.spin{display:inline-block;width:16px;height:16px;border:2px solid #2b3a52;border-top-color:#2dd4bf;border-radius:50%;animation:s .7s linear infinite;vertical-align:-3px;margin-right:8px}
@keyframes s{to{transform:rotate(360deg)}}
</style></head><body>
<div class="wrap">
<span class="badge">Live demo &middot; Python &middot; FastAPI</span>
<h1>LLM Gateway<br>Provider Failover &amp; Budgets</h1>
<p class="sub">Calling LLM providers directly risks surprise bills and outages. I built one gateway every call runs through — automatic provider failover, per-team API keys, budgets and rate limits.</p>
<div class="grid">
<div class="card"><b>Automatic failover</b><p>Provider down? The next one in the chain answers, no downtime.</p></div>
<div class="card"><b>Budget guard</b><p>Team budget exhausted returns a clean 402 — never a surprise bill.</p></div>
<div class="card"><b>Rate limits</b><p>Per-team limits return 429, with Prometheus metrics on top.</p></div>
</div>
<div class="demo">
<label for="q">Send a message through the gateway</label>
<div class="row"><input id="q" placeholder="e.g. Explain RAG in one line" onkeydown="if(event.key==='Enter')send()">
<button id="btn" onclick="send()">Send</button></div>
<div class="chips">
<button class="chip" onclick="sample(this)">Explain RAG in one line</button>
<button class="chip" onclick="sample(this)">What is a rate limit?</button>
</div>
<div class="out" id="out"></div>
</div>
<div class="links"><a href="/docs">API docs</a><a href="/health">Health</a>
<a href="https://github.com/vishal-chavhan-1/llm-gateway">GitHub source</a>
<a href="https://vishalchavhan.info">Portfolio</a></div>
<footer>Built by Vishal Chavhan &middot; Pune, India &middot; Demo team key, low limits</footer>
</div>
<script>
const out=document.getElementById('out'),btn=document.getElementById('btn'),q=document.getElementById('q');
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function sample(el){q.value=el.textContent.trim();send()}
async function send(){
 const content=q.value.trim(); if(!content){q.focus();return}
 btn.disabled=true; out.style.display='block';
 out.innerHTML='<div class="answer"><span class="spin"></span>Routing through gateway…</div>';
 try{
  const r=await fetch('/v1/chat',{method:'POST',
   headers:{'Content-Type':'application/json','X-API-Key':'demo-key-123'},
   body:JSON.stringify({messages:[{role:'user',content:content}]})});
  if(r.status===402) throw new Error('Demo budget exhausted (402) — that is the budget guard working. Try again later.');
  if(r.status===429) throw new Error('Rate limit hit (429) — too many requests. Wait a few seconds and retry.');
  if(!r.ok) throw new Error('Request failed ('+r.status+'). Please try again.');
  const d=await r.json();
  let h='<div class="answer">'+esc(d.text||'No reply returned.')+'</div>';
  let meta=[];
  if(d.provider)meta.push('Provider: '+d.provider);
  if(d.model)meta.push('Model: '+d.model);
  if(d.latency_ms!=null)meta.push(d.latency_ms+' ms');
  if(d.fallback_attempts&&d.fallback_attempts.length)meta.push('Failover used');
  if(meta.length)h+='<div class="meta">'+esc(meta.join(' · '))+'</div>';
  out.innerHTML=h;
 }catch(e){out.innerHTML='<div class="answer err">'+esc(e.message||'Something went wrong. Please try again.')+'</div>'}
 btn.disabled=false;
}
</script></body></html>'''


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def landing():
    return LANDING_HTML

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
