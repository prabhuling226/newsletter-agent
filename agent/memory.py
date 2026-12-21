"""Persistent history and preferences stored in data/."""
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
HISTORY_FILE = DATA_DIR / "history.json"
PREFS_FILE = DATA_DIR / "preferences.json"
_MEM_LOCK = threading.Lock()

_DEFAULT_PREFS = {
    "topics": ["AI agents", "AI agent frameworks", "LLM tooling"],
    "tone": "professional",
    "avoid": ["crypto", "celebrity"],
    "max_articles": 5,
}


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    _ensure_data_dir()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load_preferences() -> dict:
    with _MEM_LOCK:
        prefs = _read_json(PREFS_FILE, None)
        if not isinstance(prefs, dict):
            prefs = dict(_DEFAULT_PREFS)
            _write_json(PREFS_FILE, prefs)
        for k, v in _DEFAULT_PREFS.items():
            prefs.setdefault(k, v)
        return prefs


def save_preferences(prefs: dict) -> dict:
    with _MEM_LOCK:
        merged = dict(_DEFAULT_PREFS)
        if isinstance(prefs, dict):
            merged.update(prefs)
        _write_json(PREFS_FILE, merged)
        return merged


def update_preferences(partial: dict) -> dict:
    prefs = load_preferences()
    prefs.update({k: v for k, v in partial.items() if v is not None})
    return save_preferences(prefs)


def load_history() -> list[dict]:
    with _MEM_LOCK:
        data = _read_json(HISTORY_FILE, [])
        return data if isinstance(data, list) else []


def append_history(entry: dict) -> list[dict]:
    with _MEM_LOCK:
        history = _read_json(HISTORY_FILE, [])
        if not isinstance(history, list):
            history = []
        entry = dict(entry)
        entry.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
        history.append(entry)
        _write_json(HISTORY_FILE, history[-200:])
        return history


def recent_history(n: int = 5) -> list[dict]:
    history = load_history()
    return list(reversed(history[-n:]))


def prefs_to_goal_suffix(prefs: dict) -> str:
    bits = []
    if prefs.get("tone"):
        bits.append(f"Tone: {prefs['tone']}.")
    if prefs.get("avoid"):
        bits.append("Avoid: " + ", ".join(prefs["avoid"]) + ".")
    if prefs.get("max_articles"):
        bits.append(f"Cover about {prefs['max_articles']} articles.")
    return " ".join(bits)