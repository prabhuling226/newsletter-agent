"""In-memory + disk-backed response cache with TTL."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

CACHE_DIR = Path(os.getenv("CACHE_DIR", "data/cache"))
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_CACHE_ENTRIES = int(os.getenv("MAX_CACHE_ENTRIES", "100"))

_LOCK = threading.Lock()
_MEM: dict[str, dict] = {}


def make_key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:32]


def _cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{key}.json"


def get(key: str):
    with _LOCK:
        entry = _MEM.get(key)
        if entry and entry.get("expires", 0) > time.time():
            return entry["value"]
        path = _cache_path(key)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("expires", 0) > time.time():
                    _MEM[key] = data
                    return data["value"]
            except Exception:
                pass
        return None


def set(key: str, value) -> None:
    entry = {"value": value, "expires": time.time() + CACHE_TTL}
    with _LOCK:
        _MEM[key] = entry
        if len(_MEM) > MAX_CACHE_ENTRIES:
            now = time.time()
            for k in list(_MEM.keys()):
                if _MEM[k].get("expires", 0) <= now:
                    _MEM.pop(k, None)
        try:
            _cache_path(key).write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass


def clear() -> None:
    with _LOCK:
        _MEM.clear()
        if CACHE_DIR.exists():
            for p in CACHE_DIR.glob("*.json"):
                try:
                    p.unlink()
                except Exception:
                    pass


def stats() -> dict:
    now = time.time()
    with _LOCK:
        mem_active = sum(1 for e in _MEM.values() if e.get("expires", 0) > now)
    disk_count = len(list(CACHE_DIR.glob("*.json"))) if CACHE_DIR.exists() else 0
    return {"memory_active": mem_active, "disk_entries": disk_count, "ttl_seconds": CACHE_TTL}