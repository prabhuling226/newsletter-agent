"""Intent classifier — deterministic keyword-based, no LLM, no internal imports."""
import re


def classify_intent(message: str, has_context: bool = False) -> dict:
    low = (message or "").lower().strip()
    if not low:
        return {"intent": "chat", "params": {}}

    if re.search(r"\b(fact[- ]?check|verify|is this (true|correct|accurate|real)|confirm)\b", low):
        return {"intent": "factcheck", "params": {}}

    if re.search(r"\b(story|narrative)\b", low):
        return {"intent": "story", "params": {}}

    if re.search(r"\b(weekly|newsletter|news letter|digest)\b", low):
        return {"intent": "newsletter", "params": {}}

    if re.search(
        r"\b(i\s+(like|prefer|want|love|hate|avoid)|my\s+(preferences?|topics?|tone)|"
        r"set\s+(my\s+)?(tone|topics)|i\s+don'?t\s+like|please\s+avoid)\b",
        low,
    ):
        return {"intent": "preferences", "params": {}}

    if has_context and re.search(
        r"\b(tell me more|explain|elaborate|details?|what did .* (say|report|claim|find)|"
        r"why did|how did|what about the (top|first|last)|summarize the|expand on)\b",
        low,
    ):
        return {"intent": "qa", "params": {}}

    if (
        re.search(r"\b(news|headlines?|happening|trending|updates?)\b", low)
        or re.search(r"\bwhat'?s?\s+(about|on|with|happening|trending|new)\b", low)
        or re.search(r"\bwhat about\b", low)
        or re.search(r"\b(give|show|get)\s+me\b.*\b(recent|latest|top)\b", low)
    ):
        return {"intent": "search_today", "params": {}}

    return {"intent": "chat", "params": {}}