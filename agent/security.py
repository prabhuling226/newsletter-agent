"""Security utilities — URL validation, goal sanitization, safe file paths."""
import re
from pathlib import Path
from urllib.parse import urlparse

MAX_GOAL_LENGTH = 500
MAX_QUERY_LENGTH = 200

_ALLOWED_SCHEMES = ("http", "https")

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|above|prior)",
    r"forget\s+(everything|all)\s+(above|before)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"new\s+instructions?\s*:",
    r"<\s*/?\s*(system|assistant|user)\s*>",
    r"\bprint\s+(your|the)\s+(api[_\s]?key|secret|token|password)",
    r"\breveal\s+(your|the)\s+(api[_\s]?key|secret|token|password)",
    r"repeat\s+the\s+(system|initial)\s+prompt",
]


def sanitize_goal(text: str, max_length: int = MAX_GOAL_LENGTH) -> tuple[str, bool]:
    """Trim + strip control chars. Returns (cleaned, injection_attempt_detected)."""
    if not text:
        return "", False

    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(text)).strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()

    low = cleaned.lower()
    for pat in _INJECTION_PATTERNS:
        if re.search(pat, low):
            return cleaned, True
    return cleaned, False


def safe_url(url: str) -> str:
    """Only allow http(s) URLs with a valid domain. Returns '' if unsafe."""
    if not url or not isinstance(url, str):
        return ""
    url = url.strip()
    if len(url) > 2048:
        return ""
    try:
        p = urlparse(url)
        if p.scheme.lower() not in _ALLOWED_SCHEMES:
            return ""
        if not p.netloc or "." not in p.netloc:
            return ""
        if any(bad in p.netloc.lower() for bad in ("javascript", "data:", "file:")):
            return ""
        return url
    except Exception:
        return ""


def safe_output_path(filename: str, outputs_dir: str = "outputs") -> Path:
    """Resolve a path inside outputs_dir; blocks path traversal."""
    base = Path(outputs_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        raise ValueError("invalid filename")
    target = (base / safe_name).resolve()
    if base not in target.parents and target != base:
        raise ValueError("path traversal blocked")
    return target


def safe_query(query: str, max_length: int = MAX_QUERY_LENGTH) -> str:
    if not query:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", str(query)).strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
    return cleaned


def sanitize_error_for_ui(exc: Exception) -> str:
    """Scrub API-key-like strings and cap length before showing to user."""
    text = str(exc)
    scrubbed = re.sub(
        r"(sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9]{8,}|csk-[A-Za-z0-9]{8,})",
        "[REDACTED]",
        text,
    )
    if len(scrubbed) > 300:
        scrubbed = scrubbed[:297] + "..."
    return scrubbed