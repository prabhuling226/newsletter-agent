"""Central config — Gemini once + local Qwen fallback, auto model detection, locks."""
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

import json
import os
import threading
import time
import urllib.request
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
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen2.5:7b").strip()
QWEN_FAST_MODEL = os.getenv("QWEN_FAST_MODEL", "").strip()
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://localhost:11434").strip()
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "ollama").strip()
QWEN_NUM_PREDICT = int(os.getenv("QWEN_NUM_PREDICT", "320"))
QWEN_NUM_CTX = int(os.getenv("QWEN_NUM_CTX", "4096"))
QWEN_KEEP_ALIVE = os.getenv("QWEN_KEEP_ALIVE", "10m")

# --- Agent behavior ---
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
MAX_ARTICLES_IN_NEWSLETTER = int(os.getenv("MAX_ARTICLES_IN_NEWSLETTER", "5"))
MIN_QUALITY_SCORE = int(os.getenv("MIN_QUALITY_SCORE", "6"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", "outputs")

# --- Concurrency locks ---
AGENT_RUN_LOCK = threading.Lock()
OLLAMA_LOCK = threading.Lock()

_LLM_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
LLM_MIN_INTERVAL_SECONDS = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0.3"))

CURRENT_YEAR = time.strftime("%Y")
CURRENT_DATE = time.strftime("%Y-%m-%d")


def pace_llm_call() -> None:
    global _LAST_CALL_TS
    with _LLM_LOCK:
        wait = LLM_MIN_INTERVAL_SECONDS - (time.time() - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.time()


@lru_cache(maxsize=1)
def resolve_ollama_models() -> tuple[str, str]:
    """Return (main_model, fast_model) installed in Ollama."""
    if not QWEN_USE_OLLAMA:
        return QWEN_MODEL, QWEN_FAST_MODEL or QWEN_MODEL

    try:
        url = QWEN_BASE_URL.rstrip("/") + "/api/tags"
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        names = [m.get("name", "") for m in data.get("models", []) if m.get("name")]

        main = QWEN_MODEL
        if main not in names:
            for preferred in ("qwen2.5:7b", "qwen2.5:3b", "qwen3:8b", "qwen3:4b"):
                if preferred in names:
                    main = preferred
                    break
            else:
                qw = [n for n in names if "qwen" in n.lower()]
                if qw:
                    main = qw[0]

        fast_candidates = []
        if QWEN_FAST_MODEL:
            fast_candidates.append(QWEN_FAST_MODEL)
        fast_candidates += ["qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"]

        fast = main
        for c in fast_candidates:
            if c and c in names:
                fast = c
                break

        print(f"[config] Qwen main={main} fast={fast}", flush=True)
        return main, fast

    except Exception as e:
        print(f"[config] Could not query Ollama at {QWEN_BASE_URL}: {e}", flush=True)
        return QWEN_MODEL, QWEN_FAST_MODEL or QWEN_MODEL


QWEN_MODEL, QWEN_FAST_MODEL = resolve_ollama_models()


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.3, model_name: str | None = None):
    """Gemini primary model — one attempt, no retries."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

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


@lru_cache(maxsize=48)
def get_qwen_llm(
    temperature: float = 0.3,
    fast: bool = False,
    num_predict: int | None = None,
    model_name: str | None = None,
):
    """Qwen fallback via Ollama — fast=True uses smaller installed model if present."""
    if QWEN_USE_OLLAMA:
        from langchain_ollama import ChatOllama

        model = model_name or (QWEN_FAST_MODEL if fast else QWEN_MODEL)
        kwargs = dict(
            base_url=QWEN_BASE_URL,
            model=model,
            temperature=temperature,
            num_ctx=QWEN_NUM_CTX,
            num_predict=num_predict or QWEN_NUM_PREDICT,
            keep_alive=QWEN_KEEP_ALIVE,
        )
        if "qwen3" in model.lower():
            kwargs["reasoning"] = False
        return ChatOllama(**kwargs)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name or QWEN_MODEL,
        base_url=QWEN_BASE_URL,
        api_key=QWEN_API_KEY,
        temperature=temperature,
        max_retries=0,
    )