"""Session rate limiting + daily free-tier hard caps."""
import json
import os
import threading
import time
from pathlib import Path

USAGE_FILE = Path(os.getenv("USAGE_FILE", "data/usage.json"))
_LOCK = threading.Lock()

# Free-tier safety caps — enforce strictly
DAILY_MAX_LLM_CALLS = int(os.getenv("DAILY_MAX_LLM_CALLS", "18"))   # Gemini free = 20/day; leave 2 margin
DAILY_MAX_RUNS = int(os.getenv("DAILY_MAX_RUNS", "4"))              # full newsletter runs/day
SESSION_WINDOW = 3600
SESSION_MAX_RUNS = int(os.getenv("SESSION_MAX_RUNS_PER_HOUR", "5"))


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _load() -> dict:
    if not USAGE_FILE.exists():
        return {"date": _today(), "llm_calls": 0, "runs": 0}
    try:
        data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        if data.get("date") != _today():
            return {"date": _today(), "llm_calls": 0, "runs": 0}
        return data
    except Exception:
        return {"date": _today(), "llm_calls": 0, "runs": 0}


def _save(data: dict) -> None:
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    USAGE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def can_make_llm_call() -> tuple[bool, str]:
    with _LOCK:
        u = _load()
        if u.get("llm_calls", 0) >= DAILY_MAX_LLM_CALLS:
            return False, (
                f"Free-tier safety cap reached ({DAILY_MAX_LLM_CALLS} LLM calls today). "
                "This cap protects against accidental paid-tier charges. Try again tomorrow."
            )
        return True, ""


def record_llm_call() -> None:
    with _LOCK:
        u = _load()
        u["llm_calls"] = u.get("llm_calls", 0) + 1
        _save(u)


def can_start_run() -> tuple[bool, str]:
    with _LOCK:
        u = _load()
        if u.get("runs", 0) >= DAILY_MAX_RUNS:
            return False, f"Daily newsletter cap reached ({DAILY_MAX_RUNS}/day). Try again tomorrow."
        return True, ""


def record_run() -> None:
    with _LOCK:
        u = _load()
        u["runs"] = u.get("runs", 0) + 1
        _save(u)


def usage_summary() -> dict:
    u = _load()
    return {
        "date": u.get("date"),
        "llm_calls_used": u.get("llm_calls", 0),
        "llm_calls_limit": DAILY_MAX_LLM_CALLS,
        "runs_used": u.get("runs", 0),
        "runs_limit": DAILY_MAX_RUNS,
    }


def session_check(session_state) -> tuple[bool, str]:
    """Per-browser-session sliding-window rate limit."""
    now = time.time()
    ts = session_state.get("run_timestamps", [])
    ts = [t for t in ts if now - t < SESSION_WINDOW]
    if len(ts) >= SESSION_MAX_RUNS:
        return False, f"Rate limit: max {SESSION_MAX_RUNS} runs/hour. Please wait."
    ts.append(now)
    session_state["run_timestamps"] = ts
    return True, ""