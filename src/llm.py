"""One function, complete(), that sends a prompt to a local or hosted model.

Providers:
- ollama: a model running on this machine.
- gemini: Google's hosted API (needs GEMINI_API_KEY in .env).
"""

import os
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

# Paths start at the repo root, so they work from any folder.
ROOT = Path(__file__).resolve().parents[1]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
TIMEOUT_S = 300  # generous: the first local call also loads the model


def load_models():
    """Return the default model name for each provider."""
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


def _ask_ollama(prompt, model):
    host = ollama_host()
    try:
        response = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=TIMEOUT_S,
        )
    except requests.ConnectionError as error:
        raise RuntimeError(f"Cannot reach Ollama at {host}. Is the server running?") from error
    response.raise_for_status()
    data = response.json()

    text = data.get("response")
    if not text:
        raise RuntimeError(f"Ollama reply had no text (done_reason: {data.get('done_reason')}).")
    return text, data.get("prompt_eval_count"), data.get("eval_count")


def _ask_gemini(prompt, model):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
    # The key goes in a header, not the URL, because error messages print the URL.
    response = requests.post(
        f"{GEMINI_URL}/{model}:generateContent",
        headers={"x-goog-api-key": key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=TIMEOUT_S,
    )
    response.raise_for_status()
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
    return text, usage.get("promptTokenCount"), output_tokens


PROVIDERS = {"ollama": _ask_ollama, "gemini": _ask_gemini}


def complete(prompt, provider, model=None):
    """Send prompt to one provider and return the answer with speed and token counts.

    model defaults to the one listed in configs/models.yaml.
    Token counts are None if the provider did not report them.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Use one of: {', '.join(PROVIDERS)}.")
    load_dotenv(ROOT / ".env")  # does not overwrite variables that are already set
    model = model or load_models()[provider]

    start = time.perf_counter()
    text, input_tokens, output_tokens = PROVIDERS[provider](prompt, model)
    latency_s = time.perf_counter() - start

    return {
        "text": text,
        "latency_s": latency_s,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "provider": provider,
        "model": model,
    }
