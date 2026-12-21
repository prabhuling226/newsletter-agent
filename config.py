"""Central config — one Gemini attempt, then local Qwen 2.5 fallback."""
# --- Windows Smart App Control uuid_utils workaround ---
import sys
import types
import uuid

if "uuid_utils" not in sys.modules:
    _fake = types.ModuleType("uuid_utils")
    _compat = types.ModuleType("uuid_utils.compat")

    def _uuid7():
        return uuid.uuid4()

    _compat.uuid7 = _uuid7
    _fake.compat = _compat
    sys.modules["uuid_utils"] = _fake
    sys.modules["uuid_utils.compat"] = _compat
# --- End workaround ---

import os
import threading
import time
import warnings
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore", message=".*fixed sampling defaults.*")
warnings.filterwarnings("ignore", message=".*duckduckgo_search.*")

# --- Primary: Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.8-flash").strip()

# --- Fallback: Qwen via Ollama ---
QWEN_USE_OLLAMA = os.getenv("QWEN_USE_OLLAMA", "true").lower() == "true"
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen2.5:3b").strip()
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://localhost:11434").strip()
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "ollama").strip()

# --- Agent behavior ---
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
MAX_ARTICLES_IN_NEWSLETTER = int(os.getenv("MAX_ARTICLES_IN_NEWSLETTER", "5"))
MIN_QUALITY_SCORE = int(os.getenv("MIN_QUALITY_SCORE", "7"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", "outputs")

# Serialize calls and enforce a minimum gap
_LLM_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
LLM_MIN_INTERVAL_SECONDS = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0.5"))


def pace_llm_call() -> None:
    global _LAST_CALL_TS
    with _LLM_LOCK:
        wait = LLM_MIN_INTERVAL_SECONDS - (time.time() - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.time()


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.3, model_name: str | None = None):
    """Primary Gemini model — exactly one attempt, no SDK retries."""
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    model = model_name or MODEL_NAME
    kwargs = dict(
        model=model,
        google_api_key=GEMINI_API_KEY,
        max_retries=0,
    )
    if "3.8" not in model:
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)


@lru_cache(maxsize=8)
def get_qwen_llm(temperature: float = 0.3):
    """Qwen 2.5 / 3 fallback via Ollama or an OpenAI-compatible endpoint."""
    if QWEN_USE_OLLAMA:
        from langchain_ollama import ChatOllama

        kwargs = dict(
            base_url=QWEN_BASE_URL,
            model=QWEN_MODEL,
            temperature=temperature,
            num_ctx=4096,
        )
        # Only Qwen 3 supports the "thinking" toggle.
        if "qwen3" in QWEN_MODEL.lower():
            kwargs["reasoning"] = False

        return ChatOllama(**kwargs)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=QWEN_MODEL,
        base_url=QWEN_BASE_URL,
        api_key=QWEN_API_KEY,
        temperature=temperature,
        max_retries=0,
    )