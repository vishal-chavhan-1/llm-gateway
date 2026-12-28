"""LLM provider adapters. Each returns a normalised response or
raises ProviderError so the gateway can fail over to the next one.

ProviderError messages are safe to show to clients: they never contain
API keys, upstream response bodies, or internal URLs.
"""
import os
import httpx


class ProviderError(Exception):
    pass


def _estimate_tokens(messages):
    total = 0
    for m in messages or []:
        content = m.get("content", "") if isinstance(m, dict) else ""
        total += len(content) if isinstance(content, str) else 0
    return max(1, total // 4)


def _clean(result, messages):
    """Normalise/clamp an upstream result; reject malformed shapes."""
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise ProviderError("invalid upstream response")
    def _tok(value, fallback):
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return fallback
    return {
        "text": result["text"],
        "model": result.get("model") if isinstance(result.get("model"), str) else None,
        "prompt_tokens": _tok(result.get("prompt_tokens"), _estimate_tokens(messages)),
        "completion_tokens": _tok(result.get("completion_tokens"), 0),
    }


def openai_chat_url():
    """Chat-completions URL for any OpenAI-compatible provider.

    OPENAI_BASE_URL defaults to https://api.openai.com/v1; point it at
    a free provider instead, e.g. https://text.pollinations.ai (no
    signup), https://api.groq.com/openai/v1, or
    https://openrouter.ai/api/v1. Pollinations serves its
    OpenAI-compatible route under /openai, so its bare host is
    normalised here.
    """
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if "pollinations.ai" in base and base.split("pollinations.ai", 1)[1] in ("", "/"):
        base += "/openai"
    return f"{base}/chat/completions"


def openai_headers():
    """Auth header, or none for keyless providers.

    OPENAI_API_KEY=free (or none/anonymous) means "send no
    Authorization header" — Pollinations accepts a placeholder key,
    but OVHcloud/Kilo anonymous lanes reject any key at all.
    """
    key = os.getenv("OPENAI_API_KEY", "")
    if key.strip().lower() in ("", "free", "none", "anonymous"):
        return {}
    return {"Authorization": f"Bearer {key}"}


class MockProvider:
    """Always works, no API key. Lets anyone run/demo the gateway."""
    name = "mock"
    cost_per_1k = 0.0

    async def chat(self, messages, model=None, max_tokens=512):
        last = ""
        if messages and isinstance(messages[-1], dict):
            content = messages[-1].get("content", "")
            last = content if isinstance(content, str) else ""
        text = f"[mock reply] You said: {last[:200]}"
        return _clean({"text": text, "model": model or "mock-1",
                       "prompt_tokens": _estimate_tokens(messages),
                       "completion_tokens": max(1, len(text) // 4)}, messages)


class OpenAIProvider:
    name = "openai"
    cost_per_1k = 0.005  # blended estimate, tune per model

    async def chat(self, messages, model=None, max_tokens=512):
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ProviderError("provider not configured")
        try:
            async with httpx.AsyncClient(timeout=120) as c:
                r = await c.post(
                    openai_chat_url(),
                    headers=openai_headers(),
                    json={"model": model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "messages": messages,
                          "max_tokens": max_tokens})
                r.raise_for_status()
                d = r.json()
            choice = d["choices"][0]["message"]["content"]
            u = d.get("usage") or {}
            return _clean({"text": choice, "model": d.get("model", model),
                           "prompt_tokens": u.get("prompt_tokens"),
                           "completion_tokens": u.get("completion_tokens")}, messages)
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("upstream provider error") from None


class AnthropicProvider:
    name = "anthropic"
    cost_per_1k = 0.006

    async def chat(self, messages, model=None, max_tokens=512):
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("provider not configured")
        # Anthropic takes system prompts separately, not as a message role.
        system = "\n".join(m["content"] for m in messages
                           if isinstance(m, dict) and m.get("role") == "system"
                           and isinstance(m.get("content"), str))
        chat_messages = [m for m in messages
                         if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        if not chat_messages:
            raise ProviderError("no user/assistant messages for provider")
        payload = {"model": model or "claude-sonnet-4-5",
                   "max_tokens": max_tokens, "messages": chat_messages}
        if system:
            payload["system"] = system
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                r = await c.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                    json=payload)
                r.raise_for_status()
                d = r.json()
            text = "".join(b.get("text", "") for b in d.get("content", [])
                           if isinstance(b, dict) and b.get("type") == "text")
            u = d.get("usage") or {}
            return _clean({"text": text, "model": d.get("model", model),
                           "prompt_tokens": u.get("input_tokens"),
                           "completion_tokens": u.get("output_tokens")}, messages)
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("upstream provider error") from None


class OllamaProvider:
    name = "ollama"
    cost_per_1k = 0.0  # local model

    async def chat(self, messages, model=None, max_tokens=512):
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=120) as c:
                r = await c.post(f"{base}/api/chat", json={
                    "model": model or "llama3.1", "messages": messages,
                    "stream": False,
                    "options": {"num_predict": max_tokens}})
                r.raise_for_status()
                d = r.json()
            return _clean({"text": d["message"]["content"],
                           "model": d.get("model", model),
                           "prompt_tokens": d.get("prompt_eval_count"),
                           "completion_tokens": d.get("eval_count")}, messages)
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("upstream provider error") from None


ALL_PROVIDERS = {p.name: p for p in
                 [MockProvider(), OpenAIProvider(), AnthropicProvider(), OllamaProvider()]}


def provider_chain():
    """Order from env, e.g. PROVIDER_ORDER=openai,anthropic,ollama,mock.

    Unknown names are ignored, duplicates removed, and an empty/invalid
    order falls back to the mock provider so the gateway always has a
    working chain instead of failing every request with a bare 502.
    """
    order = os.getenv("PROVIDER_ORDER", "openai,anthropic,ollama,mock")
    chain, seen = [], set()
    for name in order.split(","):
        name = name.strip().lower()
        if name in ALL_PROVIDERS and name not in seen:
            seen.add(name)
            chain.append(ALL_PROVIDERS[name])
    return chain or [ALL_PROVIDERS["mock"]]
