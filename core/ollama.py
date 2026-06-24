# ── Ollama API helpers ──────────────────────────────────────────
import json
import requests
from config import (
    OLLAMA_HEALTH_URL,
    OLLAMA_TAGS_URL,
    OLLAMA_CHAT_URL,
    FALLBACK_MODELS,
    REQUEST_TIMEOUT,
)


def check_ollama_running() -> bool:
    """Return True if Ollama is reachable."""
    try:
        r = requests.get(OLLAMA_HEALTH_URL, timeout=3)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_available_models() -> list[str]:
    """
    Fetch the list of locally installed Ollama models.
    Falls back to FALLBACK_MODELS if the API is unreachable.
    """
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=5)
        r.raise_for_status()
        data = r.json()
        models = [m["name"] for m in data.get("models", [])]
        return models if models else FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def stream_chat(model_name: str, messages: list[dict], temperature: float):
    """
    Generator — yields partial text chunks from Ollama streaming API.
    Raises requests.HTTPError on bad status.
    """
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature},
    }
    with requests.post(
        OLLAMA_CHAT_URL, json=payload, stream=True, timeout=REQUEST_TIMEOUT
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
                delta = chunk.get("message", {}).get("content", "")
                if delta:
                    yield delta
                if chunk.get("done"):
                    break
            except json.JSONDecodeError:
                continue
