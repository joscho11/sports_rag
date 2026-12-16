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


class FakeClock:
    """Stands in for the time module: sleep() records the wait and jumps ahead."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    perf_counter = monotonic

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch, tmp_path):
    """No real waiting, a fresh rate limiter and a throwaway cache in every test."""
    fake = FakeClock()
    monkeypatch.setattr(llm, "time", fake)
    monkeypatch.setattr(llm, "_last_gemini_send", float("-inf"))
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "llm_cache")
    return fake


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


def failure(status, details=None, headers=None):
    """Build a fake error response, shaped like Google's."""
    response = Mock(status_code=status, headers=headers or {})
    response.json.return_value = {"error": {"details": details or []}}
    response.raise_for_status.side_effect = requests.HTTPError(str(status))
    return response


def quota(quota_id):
    return {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota_id}]}


@pytest.fixture
def no_limit(monkeypatch):
    """Turn the rate limiter off, so the only waits left are retry waits."""
    monkeypatch.setattr(llm, "_wait_for_slot", Mock())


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


@pytest.mark.parametrize("problem", [
    failure(429), failure(500), failure(502), failure(503), failure(504),
    requests.Timeout(), requests.ConnectionError(),
])
def test_gemini_retries_with_backoff(post, clock, no_limit, problem):
    post.side_effect = [problem, problem, reply(GEMINI_REPLY)]
    assert llm.complete("q", "gemini")["text"] == "hello"
    assert clock.sleeps == [1, 2]


@pytest.mark.parametrize("response, wait_s", [
    (failure(429, headers={"Retry-After": "7"}), 7),
    (failure(429, [quota("RequestsPerMinute"), {"retryDelay": "34s"}]), 34),
])
def test_gemini_waits_as_long_as_the_server_asks(post, clock, no_limit, response, wait_s):
    post.side_effect = [response, reply(GEMINI_REPLY)]
    llm.complete("q", "gemini")
    assert clock.sleeps == [wait_s]


def test_gemini_gives_up(post, clock, no_limit):
    post.return_value = failure(503)
    with pytest.raises(requests.HTTPError):
        llm.complete("q", "gemini")
    assert post.call_count == llm.MAX_ATTEMPTS
    assert clock.sleeps == [1, 2, 4, 8, 16]


def test_daily_quota_stops_at_once(post, clock):
    quota_id = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    post.return_value = failure(429, [quota(quota_id), {"retryDelay": "34s"}])
    with pytest.raises(llm.DailyQuotaError):
        llm.complete("q", "gemini")
    assert post.call_count == 1
    assert clock.sleeps == []


def test_rate_limiter_spaces_gemini_calls(post, clock):
    gap_s = 60 / llm.load_models()["gemini_rpm"]
    post.return_value = reply(GEMINI_REPLY)
    llm.complete("q", "gemini")
    assert clock.sleeps == []
    clock.now += 2  # 2 s of other work counts toward the gap
    llm.complete("q", "gemini")
    llm.complete("q", "gemini")
    assert clock.sleeps == pytest.approx([gap_s - 2, gap_s])


def test_rate_limiter_leaves_ollama_alone(post, clock):
    post.return_value = reply(OLLAMA_REPLY)
    llm.complete("q", "ollama")
    llm.complete("q", "ollama")
    assert clock.sleeps == []


def test_latency_is_the_successful_request_only(post, clock):
    replies = iter([failure(503), reply(GEMINI_REPLY)])

    def slow(*args, **kwargs):
        clock.now += 3
        return next(replies)

    post.side_effect = slow
    assert llm.complete("q", "gemini")["latency_s"] == pytest.approx(3)
    assert clock.sleeps  # there was waiting, and it was not counted


@pytest.mark.parametrize("json_mode", [False, True])
def test_settings_are_sent(post, json_mode):
    post.return_value = reply(OLLAMA_REPLY)
    llm.complete("q", "ollama", json_mode=json_mode)
    body = post.call_args.kwargs["json"]
    assert body["options"] == {"temperature": 0, "seed": 20261209, "num_ctx": 8192, "num_predict": 1024}
    assert body.get("format") == ("json" if json_mode else None)

    post.return_value = reply(GEMINI_REPLY)
    llm.complete("q", "gemini", json_mode=json_mode)
    generation = post.call_args.kwargs["json"]["generationConfig"]
    assert (generation["temperature"], generation["seed"]) == (0, 20261209)
    assert generation.get("responseMimeType") == ("application/json" if json_mode else None)


def test_ollama_context_window_is_optional_and_not_in_the_cache_key(post, monkeypatch):
    config = {**llm.load_models()}
    config.pop("ollama_num_ctx")
    monkeypatch.setattr(llm, "load_models", lambda: config)
    post.return_value = reply(OLLAMA_REPLY)
    llm.complete_cached("q", "ollama")
    assert "num_ctx" not in post.call_args.kwargs["json"]["options"]  # key absent: not sent
    config["ollama_num_ctx"] = 4096
    assert llm.complete_cached("q", "ollama")["cached"] is True  # the cache key ignores it
    assert llm.complete_cached("q2", "ollama")["cached"] is False
    assert post.call_args.kwargs["json"]["options"]["num_ctx"] == 4096


def test_cache_hit(post):
    post.return_value = reply(OLLAMA_REPLY)
    first = llm.complete_cached("q", "ollama")
    second = llm.complete_cached("q", "ollama")
    assert (first["cached"], second["cached"]) == (False, True)
    assert {**first, "cached": True} == second
    assert post.call_count == 1
    assert [p.suffix for p in llm.CACHE_DIR.iterdir()] == [".json"]


def test_cache_key_covers_the_whole_request(post):
    post.return_value = reply(OLLAMA_REPLY)
    llm.complete_cached("q", "ollama")
    llm.complete_cached("other prompt", "ollama")
    llm.complete_cached("q", "ollama", model="other")
    llm.complete_cached("q", "ollama", json_mode=True)
    post.return_value = reply(GEMINI_REPLY)
    llm.complete_cached("q", "gemini")
    assert post.call_count == 5


def test_errors_are_not_cached(post):
    post.side_effect = [requests.ConnectionError(), reply(OLLAMA_REPLY)]
    with pytest.raises(RuntimeError):
        llm.complete_cached("q", "ollama")
    assert llm.complete_cached("q", "ollama")["cached"] is False
