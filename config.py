"""Central config — Gemini primary, free-tier enforced, Groq fallback (gpt-oss safe)."""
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


def _load_streamlit_secrets_into_env() -> None:
    try:
        import streamlit as st  # noqa

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return
        try:
            for k in secrets:
                val = secrets[k]
                if isinstance(val, (str, int, float, bool)):
                    os.environ.setdefault(str(k), str(val))
        except Exception:
            pass
    except Exception:
        pass


_load_streamlit_secrets_into_env()

warnings.filterwarnings("ignore", message=".*fixed sampling defaults.*")
warnings.filterwarnings("ignore", message=".*duckduckgo_search.*")

# --- Primary: Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.8-flash").strip()

# --- Fallback: Groq ---
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "").strip()
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "").strip()
QWEN_MODEL = os.getenv("QWEN_MODEL", "openai/gpt-oss-120b").strip()
QWEN_FAST_MODEL = os.getenv("QWEN_FAST_MODEL", "openai/gpt-oss-20b").strip()

FALLBACK_ENABLED = bool(QWEN_BASE_URL and QWEN_API_KEY and QWEN_MODEL)

# --- Free-tier enforcement ---
FREE_TIER_ONLY = os.getenv("FREE_TIER_ONLY", "true").lower() == "true"

# --- Agent behavior ---
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
MAX_ARTICLES_IN_NEWSLETTER = int(os.getenv("MAX_ARTICLES_IN_NEWSLETTER", "5"))
MIN_QUALITY_SCORE = int(os.getenv("MIN_QUALITY_SCORE", "6"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", "outputs")

# --- Concurrency locks ---
AGENT_RUN_LOCK = threading.Lock()

_LLM_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
LLM_MIN_INTERVAL_SECONDS = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0.3"))

CURRENT_YEAR = time.strftime("%Y")
CURRENT_DATE = time.strftime("%Y-%m-%d")


def _validate_free_tier_safety() -> None:
    if not FREE_TIER_ONLY:
        print("[config] ⚠️ FREE_TIER_ONLY=false — paid models ALLOWED.", flush=True)
        return

    if FALLBACK_ENABLED and "openrouter.ai" in QWEN_BASE_URL.lower():
        for model in (QWEN_MODEL, QWEN_FAST_MODEL):
            if model and model != "openrouter/free" and not model.endswith(":free"):
                raise RuntimeError(
                    f"FREE_TIER_ONLY=true: refusing OpenRouter model '{model}'."
                )

    if FALLBACK_ENABLED and "cerebras.ai" in QWEN_BASE_URL.lower():
        raise RuntimeError(
            "FREE_TIER_ONLY=true: Cerebras requires a payment method. Use Groq."
        )

    print(
        f"[config] ✅ FREE_TIER_ONLY enforced | "
        f"fallback={'on' if FALLBACK_ENABLED else 'off'} | model={MODEL_NAME} | "
        f"fallback_model={QWEN_MODEL if FALLBACK_ENABLED else '—'}",
        flush=True,
    )


_validate_free_tier_safety()


def pace_llm_call() -> None:
    global _LAST_CALL_TS
    with _LLM_LOCK:
        wait = LLM_MIN_INTERVAL_SECONDS - (time.time() - _LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.time()


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.3, model_name: str | None = None):
    """Gemini primary model — one attempt, no SDK retries."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")

    from langchain_google_genai import ChatGoogleGenerativeAI

    model = model_name or MODEL_NAME
    kwargs = dict(model=model, google_api_key=GEMINI_API_KEY, max_retries=0)
    if "3.8" not in model:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


@lru_cache(maxsize=48)
def get_fallback_llm(
    temperature: float = 0.3,
    fast: bool = False,
    num_predict: int | None = None,
):
    """
    Groq fallback. Reasoning models (gpt-oss, o1, o3, o4) spend tokens on hidden
    reasoning before producing visible output — we raise the token floor so short
    JSON prompts still return a usable answer.
    """
    if not FALLBACK_ENABLED:
        raise RuntimeError(
            "Fallback not configured. Set QWEN_BASE_URL / QWEN_API_KEY / QWEN_MODEL."
        )

    from langchain_openai import ChatOpenAI

    model = QWEN_FAST_MODEL if (fast and QWEN_FAST_MODEL) else QWEN_MODEL
    is_reasoning = any(
        k in model.lower() for k in ("gpt-oss", "o1", "o3", "o4", "reason")
    )

    token_cap = num_predict or 400
    if is_reasoning:
        # Reasoning can consume 500–1200 tokens on a medium prompt.
        # Give plenty of headroom so visible output isn't starved.
        token_cap = max(token_cap, 2000)

    kwargs = dict(
        model=model,
        base_url=QWEN_BASE_URL,
        api_key=QWEN_API_KEY,
        temperature=temperature,
        max_retries=0,
        max_tokens=token_cap,
    )

    # Ask gpt-oss models to think briefly — supported as top-level param
    if is_reasoning:
        try:
            return ChatOpenAI(**kwargs, reasoning_effort="low")
        except TypeError:
            pass  # older langchain-openai — rely on token floor above

    return ChatOpenAI(**kwargs)