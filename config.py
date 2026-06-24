# ── Configuration ──────────────────────────────────────────────
import os

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
OLLAMA_HEALTH_URL = OLLAMA_BASE_URL

DEFAULT_MODEL = "qwen2.5:3b"
FALLBACK_MODELS = ["qwen2.5:3b", "llama3.2:1b", "llama3.2", "mistral"]

OUTPUT_LANGUAGES = ["English", "Hindi", "Telugu", "Tenglish", "Tamil", "Kannada"]

MIN_REVIEWS = 2
MAX_REVIEWS = 50

REQUEST_TIMEOUT = 300  # seconds
