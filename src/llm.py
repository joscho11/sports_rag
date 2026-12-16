"""One function, complete(), that sends a prompt to a local or hosted model.

Providers:
- ollama: a model running on this machine.
- gemini: Google's hosted API (needs GEMINI_API_KEY in .env).

complete_cached() is the same, but remembers answers so a repeated request costs nothing.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

# Paths start at the repo root, so they work from any folder.
ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw" / "llm_cache"  # gitignored
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
TIMEOUT_S = 300  # generous: the first local call also loads the model
RETRY_STATUSES = {429, 500, 502, 503, 504}  # busy or temporarily broken, worth another try
MAX_ATTEMPTS = 6  # Gemini only. Waits of 1, 2, 4, 8, 16 s unless the server names one
DEFAULT_GEMINI_RPM = 10

_last_gemini_send = float("-inf")  # when the previous Gemini request left


class DailyQuotaError(RuntimeError):
    """The daily quota is used up, so retrying today will not help."""


def load_models():
    """Return configs/models.yaml: the default model per provider and the call settings."""
    return yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))


def ollama_host():
    """Return the Ollama server address as a URL we can connect to."""
    host = os.getenv("OLLAMA_HOST") or "http://localhost:11434"
    if "://" not in host:
        if ":" not in host:
            host += ":11434"
        host = "http://" + host
    # 0.0.0.0 means "listen on every address". A client cannot connect to it on Windows.
    return host.replace("0.0.0.0", "localhost").rstrip("/")


def _sampling(config):
    """Settings that keep answers as repeatable as the provider allows."""
    return {"temperature": config["temperature"], "seed": config["seed"]}


def _timed_post(url, **kwargs):
    """POST and also return how many seconds this one request took."""
    start = time.perf_counter()
    response = requests.post(url, timeout=TIMEOUT_S, **kwargs)
    return response, time.perf_counter() - start


def _wait_for_slot(rpm):
    """Space Gemini requests evenly, so we send at most rpm of them per minute."""
    global _last_gemini_send
    wait_s = _last_gemini_send + 60 / rpm - time.monotonic()
    if wait_s > 0:
        time.sleep(wait_s)
    _last_gemini_send = time.monotonic()


def _error_details(response):
    """Return the "details" list of a Google error reply, or [] if there is none."""
    try:
        return response.json()["error"]["details"]
    except (ValueError, KeyError, TypeError):
        return []


def _is_daily_quota(details):
    """True if the quota that ran out is a per-day one."""
    return any("PerDay" in violation.get("quotaId", "")
               for detail in details for violation in detail.get("violations", []))


def _asked_delay(response, details):
    """Return the seconds the server asked us to wait, or None if it did not say."""
    asked = [response.headers.get("Retry-After")] + [d.get("retryDelay") for d in details]
    for value in asked:
        try:
            return float(value.rstrip("s"))  # RetryInfo looks like "34s"
        except (AttributeError, ValueError):
            pass
    return None


def _post_gemini(url, rpm, **kwargs):
    """POST to Gemini, waiting and trying again after busy or flaky replies."""
    for attempt in range(MAX_ATTEMPTS):
        _wait_for_slot(rpm)
        last_try = attempt == MAX_ATTEMPTS - 1
        delay_s = 2 ** attempt
        try:
            response, latency_s = _timed_post(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            if last_try:
                raise
        else:
            if response.status_code not in RETRY_STATUSES:
                response.raise_for_status()
                return response, latency_s
            details = _error_details(response)
            if response.status_code == 429 and _is_daily_quota(details):
                raise DailyQuotaError("Gemini daily quota is used up. Try again after it resets.")
            if last_try:
                response.raise_for_status()
            asked_s = _asked_delay(response, details)
            delay_s = delay_s if asked_s is None else asked_s
        time.sleep(delay_s)


def _ask_ollama(prompt, model, config, json_mode):
    host = ollama_host()
    body = {"model": model, "prompt": prompt, "stream": False, "options": _sampling(config)}
    if "ollama_num_ctx" in config:
        # Ollama's default window is small and silently cuts a long prompt, so ask for more.
        # Kept out of _sampling() so the cache key, and every saved answer, stays valid.
        body["options"]["num_ctx"] = config["ollama_num_ctx"]
    # At temperature 0 llama3.2:3b can repeat itself for tens of thousands of tokens and time out.
    body["options"]["num_predict"] = 1024
    if json_mode:
        body["format"] = "json"
    try:
        response, latency_s = _timed_post(f"{host}/api/generate", json=body)
    except requests.ConnectionError as error:
        raise RuntimeError(f"Cannot reach Ollama at {host}. Is the server running?") from error
    response.raise_for_status()
    data = response.json()

    text = data.get("response")
    if not text:
        raise RuntimeError(f"Ollama reply had no text (done_reason: {data.get('done_reason')}).")
    return text, data.get("prompt_eval_count"), data.get("eval_count"), latency_s


def _ask_gemini(prompt, model, config, json_mode):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
    generation = _sampling(config)
    if json_mode:
        generation["responseMimeType"] = "application/json"
    # The key goes in a header, not the URL, because error messages print the URL.
    response, latency_s = _post_gemini(
        f"{GEMINI_URL}/{model}:generateContent",
        config.get("gemini_rpm", DEFAULT_GEMINI_RPM),
        headers={"x-goog-api-key": key},
        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": generation},
    )
    data = response.json()

    # A blocked prompt can come back with no candidates, or a candidate with no parts.
    candidate = (data.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts)
    if not text:
        reason = candidate.get("finishReason") or data.get("promptFeedback", {}).get("blockReason")
        raise RuntimeError(f"Gemini reply had no text (reason: {reason}).")

    usage = data.get("usageMetadata", {})
    output_tokens = usage.get("candidatesTokenCount")
    if output_tokens is not None:
        # Thinking tokens are generated output too, but are counted separately.
        output_tokens += usage.get("thoughtsTokenCount", 0)
    return text, usage.get("promptTokenCount"), output_tokens, latency_s


PROVIDERS = {"ollama": _ask_ollama, "gemini": _ask_gemini}


def complete(prompt, provider, model=None, json_mode=False):
    """Send prompt to one provider and return the answer with speed and token counts.

    model defaults to the one listed in configs/models.yaml.
    json_mode asks the model to answer with JSON only.
    latency_s covers the successful request only, not rate-limit waits or retries.
    Token counts are None if the provider did not report them.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Use one of: {', '.join(PROVIDERS)}.")
    load_dotenv(ROOT / ".env")  # does not overwrite variables that are already set
    config = load_models()
    model = model or config[provider]

    ask = PROVIDERS[provider]
    text, input_tokens, output_tokens, latency_s = ask(prompt, model, config, json_mode)

    return {
        "text": text,
        "latency_s": latency_s,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "provider": provider,
        "model": model,
    }


def complete_cached(prompt, provider, model=None, json_mode=False):
    """Like complete(), but reuse the saved answer for the exact same request.

    Adds "cached" (True or False). A cached answer keeps the latency and token counts of
    the original call. Errors are never saved.
    """
    config = load_models()
    model = model or config.get(provider)
    params = {**_sampling(config), "json_mode": json_mode}
    request = {"provider": provider, "model": model, "params": params, "prompt": prompt}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}

    result = complete(prompt, provider, model, json_mode)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Write a temporary file first, so a crash cannot leave half an answer behind.
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(temp, path)
    return {**result, "cached": False}
