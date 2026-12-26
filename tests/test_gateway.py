import os
os.environ["PROVIDER_ORDER"] = "openai,mock"  # openai has no key -> must fall back

from fastapi.testclient import TestClient
from app.main import app
from app.limiter import TokenBucket

client = TestClient(app)
KEY = {"X-API-Key": "demo-key-123"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["providers"] == ["openai", "mock"]


def test_requires_api_key():
    r = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401


def test_fallback_to_mock_when_openai_unavailable():
    r = client.post("/v1/chat", headers=KEY,
                    json={"messages": [{"role": "user", "content": "hello gateway"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "mock"
    assert body["fallback_attempts"][0]["provider"] == "openai"
    assert "hello gateway" in body["text"]


def test_usage_tracks_requests():
    client.post("/v1/chat", headers=KEY,
                json={"messages": [{"role": "user", "content": "count me"}]})
    r = client.get("/v1/usage", headers=KEY)
    assert r.status_code == 200
    assert r.json()["requests"] >= 1
    assert r.json()["budget_remaining_usd"] <= 5.0


def test_metrics_endpoint():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "llm_gateway_" in r.text


def test_token_bucket_limits():
    bucket = TokenBucket(capacity=2, refill_per_sec=0)
    assert bucket.allow() and bucket.allow()
    assert not bucket.allow()
