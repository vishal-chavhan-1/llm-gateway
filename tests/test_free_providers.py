"""OPENAI_BASE_URL lets any OpenAI-compatible free provider plug in."""
from app.providers import openai_chat_url


def test_default_is_openai(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert openai_chat_url() == "https://api.openai.com/v1/chat/completions"


def test_pollinations_bare_host_normalised(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.pollinations.ai")
    assert openai_chat_url() == \
        "https://text.pollinations.ai/openai/chat/completions"


def test_groq_and_openrouter(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1/")
    assert openai_chat_url() == \
        "https://api.groq.com/openai/v1/chat/completions"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    assert openai_chat_url() == \
        "https://openrouter.ai/api/v1/chat/completions"


def test_free_key_means_no_auth_header(monkeypatch):
    from app.providers import openai_headers
    monkeypatch.setenv("OPENAI_API_KEY", "free")
    assert openai_headers() == {}
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    assert openai_headers() == {"Authorization": "Bearer sk-real"}
