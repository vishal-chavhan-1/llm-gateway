"""Regression tests from the bug-hunt audit (15+ checks)."""
import os
os.environ["PROVIDER_ORDER"] = "openai,mock"
os.environ.pop("OPENAI_API_KEY", None)

import pytest
from fastapi.testclient import TestClient

from app import main
from app.limiter import TeamGuard, validate_teams
from app.providers import provider_chain

client = TestClient(main.app, raise_server_exceptions=False)
KEY = {"X-API-Key": "demo-key-123"}
HI = {"messages": [{"role": "user", "content": "hi"}]}


def test_wrong_key_401():
    assert client.post("/v1/chat", headers={"X-API-Key": "nope"}, json=HI).status_code == 401


def test_missing_content_is_422_not_500():
    r = client.post("/v1/chat", headers=KEY, json={"messages": [{"role": "user"}]})
    assert r.status_code == 422


def test_non_string_content_is_422_not_500():
    r = client.post("/v1/chat", headers=KEY,
                    json={"messages": [{"role": "user", "content": 123}]})
    assert r.status_code == 422


def test_bad_role_and_no_user_message_422():
    assert client.post("/v1/chat", headers=KEY, json={
        "messages": [{"role": "hacker", "content": "hi"}]}).status_code == 422
    assert client.post("/v1/chat", headers=KEY, json={
        "messages": [{"role": "system", "content": "hi"}]}).status_code == 422


@pytest.mark.parametrize("max_tokens", [0, -5, 8193, 999999999])
def test_max_tokens_bounds(max_tokens):
    r = client.post("/v1/chat", headers=KEY, json={**HI, "max_tokens": max_tokens})
    assert r.status_code == 422


def test_oversized_message_rejected_unicode_ok():
    big = {"messages": [{"role": "user", "content": "x" * 20001}]}
    assert client.post("/v1/chat", headers=KEY, json=big).status_code == 422
    ok = {"messages": [{"role": "user", "content": "héllo 🌍 दुनिया"}]}
    assert client.post("/v1/chat", headers=KEY, json=ok).status_code == 200


def test_blank_model_treated_as_none():
    r = client.post("/v1/chat", headers=KEY, json={**HI, "model": "   "})
    assert r.status_code == 200
    assert r.json()["model"] == "mock-1"


def test_invalid_provider_order_falls_back_to_mock(monkeypatch):
    monkeypatch.setenv("PROVIDER_ORDER", "bogus,,,")
    assert [p.name for p in provider_chain()] == ["mock"]
    monkeypatch.setenv("PROVIDER_ORDER", "mock,mock,openai")
    assert [p.name for p in provider_chain()] == ["mock", "openai"]


def test_all_providers_fail_502_shape_and_rate_refund(monkeypatch):
    monkeypatch.setenv("PROVIDER_ORDER", "openai,anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    before = main.guard.usage(main.guard.team_for_key("demo-key-123"))["requests"]
    r = client.post("/v1/chat", headers=KEY, json=HI)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert detail["error"] == "All providers failed"
    assert [a["provider"] for a in detail["attempts"]] == ["openai", "anthropic"]
    # Errors must not leak env var names / internals.
    assert all("API_KEY" not in a["error"] for a in detail["attempts"])
    after = main.guard.usage(main.guard.team_for_key("demo-key-123"))["requests"]
    assert after == before  # failed request not counted as usage


def test_budget_blocks_priced_chain_when_tiny(monkeypatch):
    # Chain includes a priced provider, so worst-case estimate > tiny budget.
    monkeypatch.setenv("PROVIDER_ORDER", "openai,mock")
    team = {"name": "broke", "rpm": 100, "budget_usd": 0.000001}
    guard = TeamGuard({"k": dict(team)})
    assert guard.check_budget(team, estimated_cost_usd=0.003) is False
    assert guard.check_budget(team, estimated_cost_usd=0.0) is True  # free = no block
    # End-to-end: swap guard for a broke team and expect 402.
    monkeypatch.setattr(main, "guard", guard)
    r = client.post("/v1/chat", headers={"X-API-Key": "k"}, json=HI)
    assert r.status_code == 402


def test_rate_limit_429(monkeypatch):
    guard = TeamGuard({"k": {"name": "tiny", "rpm": 3, "budget_usd": 5.0}})
    monkeypatch.setattr(main, "guard", guard)
    monkeypatch.setenv("PROVIDER_ORDER", "mock")
    codes = [client.post("/v1/chat", headers={"X-API-Key": "k"}, json=HI).status_code
             for _ in range(5)]
    assert codes[:3] == [200, 200, 200]
    assert codes[3:] == [429, 429]


def test_validate_teams_rejects_bad_config():
    for bad in [{}, {"k": {"name": "x"}},
                {"k": {"name": "x", "rpm": 0, "budget_usd": 1}},
                {"k": {"name": "x", "rpm": 10, "budget_usd": -1}},
                {"a": {"name": "dup", "rpm": 1, "budget_usd": 1},
                 "b": {"name": "dup", "rpm": 1, "budget_usd": 1}}]:
        with pytest.raises(ValueError):
            validate_teams(bad)


def test_metrics_label_escaping_and_families():
    assert main._escape_label('a"b\\c\nd') == 'a\\"b\\\\c\\nd'
    text = client.get("/metrics").text
    assert "# TYPE llm_gateway_provider_failures_total counter" in text
    assert "# TYPE llm_gateway_latency_seconds_sum counter" in text


def test_metrics_token_when_configured(monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "s3cret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics",
                      headers={"X-Metrics-Token": "s3cret"}).status_code == 200


def test_concurrent_requests_no_corruption(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    guard = TeamGuard({"k": {"name": "conc", "rpm": 10000, "budget_usd": 5.0}})
    monkeypatch.setattr(main, "guard", guard)
    monkeypatch.setenv("PROVIDER_ORDER", "mock")
    with ThreadPoolExecutor(20) as ex:
        codes = list(ex.map(
            lambda i: client.post("/v1/chat", headers={"X-API-Key": "k"},
                                  json=HI).status_code, range(40)))
    assert codes == [200] * 40
    assert guard.usage(guard.team_for_key("k"))["requests"] == 40
