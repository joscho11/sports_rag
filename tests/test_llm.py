"""Tests for src/llm.py. requests.post is faked, so nothing leaves this machine."""

from unittest.mock import Mock

import pytest
import requests

from src import llm

FAKE_KEY = "test-key-not-real"
OLLAMA_REPLY = {"response": "hi", "prompt_eval_count": 5, "eval_count": 7}
GEMINI_REPLY = {
    "candidates": [{"content": {"parts": [{"text": "hel"}, {"text": "lo"}]}}],
    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7},
}


@pytest.fixture(autouse=True)
def post(monkeypatch):
    """Fake requests.post, and keep the real .env out of every test."""
    fake = Mock()
    monkeypatch.setattr(requests, "post", fake)
    monkeypatch.setattr(llm, "load_dotenv", Mock())
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return fake


def reply(data):
    """Build a fake HTTP response that returns data as JSON."""
    return Mock(json=Mock(return_value=data))


def test_ollama_parser(post):
    post.return_value = reply(OLLAMA_REPLY)
    result = llm.complete("q", "ollama")
    assert result["text"] == "hi"
    assert (result["input_tokens"], result["output_tokens"]) == (5, 7)
    assert result["provider"] == "ollama"
    assert result["latency_s"] >= 0
    assert post.call_args.args[0] == "http://localhost:11434/api/generate"
    assert post.call_args.kwargs["json"]["stream"] is False


def test_gemini_parser(post):
    post.return_value = reply(GEMINI_REPLY)
    result = llm.complete("q", "gemini")
    assert result["text"] == "hello"
    assert (result["input_tokens"], result["output_tokens"]) == (5, 7)
    assert result["provider"] == "gemini"


def test_gemini_adds_thinking_tokens(post):
    usage = {"promptTokenCount": 5, "candidatesTokenCount": 7, "thoughtsTokenCount": 3}
    post.return_value = reply({**GEMINI_REPLY, "usageMetadata": usage})
    assert llm.complete("q", "gemini")["output_tokens"] == 10


@pytest.mark.parametrize("provider, data", [
    ("ollama", {"response": "hi"}),
    ("gemini", {"candidates": GEMINI_REPLY["candidates"]}),
])
def test_missing_token_counts_are_none(post, provider, data):
    post.return_value = reply(data)
    result = llm.complete("q", provider)
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None


@pytest.mark.parametrize("provider, data", [("ollama", OLLAMA_REPLY), ("gemini", GEMINI_REPLY)])
def test_default_and_override_model(post, provider, data):
    post.return_value = reply(data)
    assert llm.complete("q", provider)["model"] == llm.load_models()[provider]
    assert llm.complete("q", provider, model="other")["model"] == "other"
    sent = post.call_args.kwargs["json"].get("model") or post.call_args.args[0]
    assert "other" in sent


def test_key_is_in_header_not_url(post):
    post.return_value = reply(GEMINI_REPLY)
    llm.complete("q", "gemini")
    assert FAKE_KEY not in post.call_args.args[0]
    assert post.call_args.kwargs["headers"]["x-goog-api-key"] == FAKE_KEY
    assert post.call_args.kwargs["timeout"] == llm.TIMEOUT_S


@pytest.mark.parametrize("value, expected", [
    ("0.0.0.0", "http://localhost:11434"),
    ("0.0.0.0:8000", "http://localhost:8000"),
    ("http://myhost:11434/", "http://myhost:11434"),
])
def test_ollama_host_is_normalized(monkeypatch, value, expected):
    monkeypatch.setenv("OLLAMA_HOST", value)
    assert llm.ollama_host() == expected


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        llm.complete("q", "nope")


def test_missing_key(monkeypatch, post):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"):
        llm.complete("q", "gemini")
    post.assert_not_called()


def test_ollama_not_running(post):
    post.side_effect = requests.ConnectionError()
    with pytest.raises(RuntimeError, match="Is the server running"):
        llm.complete("q", "ollama")


@pytest.mark.parametrize("provider, data", [
    ("ollama", {"response": ""}),
    ("gemini", {"promptFeedback": {"blockReason": "SAFETY"}}),
    ("gemini", {"candidates": [{"finishReason": "MAX_TOKENS", "content": {}}]}),
])
def test_reply_with_no_text(post, provider, data):
    post.return_value = reply(data)
    with pytest.raises(RuntimeError, match="no text"):
        llm.complete("q", provider)


def test_http_error_is_raised(post):
    post.return_value.raise_for_status.side_effect = requests.HTTPError("429")
    with pytest.raises(requests.HTTPError):
        llm.complete("q", "gemini")
