"""Cross-source fact-checker with honest verdict taxonomy."""
import re
from agent.nodes import _invoke_llm
from agent.tools import extract_json, search_news

_VERDICTS = ("SUPPORTED", "DISPUTED", "UNVERIFIED", "OPINION")
_FC_PROMPT = """Evaluate the CLAIM using ONLY the SOURCES below.

CLAIM: {claim}

SOURCES:
{sources}

Rules:
- SUPPORTED: at least 2 independent sources back it
- DISPUTED: sources contradict it
- UNVERIFIED: not enough coverage
- OPINION: prediction/opinion, not a fact

Return JSON only:
{{"verdict": "...", "confidence": <0-100>, "reasoning": "...", "evidence": [<indices>]}}"""


def _keywords_from_claim(claim: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", claim)
    stop = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "at",
            "by", "for", "with", "and", "or", "but", "that", "this", "it", "as", "from"}
    return " ".join([w for w in words if w.lower() not in stop][:8])


def _format_sources(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {s.get('title','')}\n    {s.get('snippet','')[:280]}\n    URL: {s.get('url','')}"
        for i, s in enumerate(sources)
    )


def check_claim(claim: str) -> dict:
    claim = (claim or "").strip()
    if not claim:
        return {"verdict": "UNVERIFIED", "confidence": 0, "reasoning": "No claim provided.", "evidence": [], "all_sources": []}
    sources = []
    try:
        sources = search_news(_keywords_from_claim(claim), max_results=5)
    except Exception as e:
        print(f"[factcheck] search failed: {e}", flush=True)
    if not sources:
        return {"verdict": "UNVERIFIED", "confidence": 10, "reasoning": "No corroborating sources found.", "evidence": [], "all_sources": []}
    prompt = _FC_PROMPT.format(claim=claim, sources=_format_sources(sources))
    text = _invoke_llm(0.1, prompt, "factcheck", fast=True, max_tokens=160)
    data = extract_json(text)
    if not isinstance(data, dict):
        return {"verdict": "UNVERIFIED", "confidence": 20, "reasoning": "Could not parse model output.", "evidence": [], "all_sources": [{"title": s.get("title",""), "url": s.get("url","")} for s in sources[:5]]}
    verdict = str(data.get("verdict", "UNVERIFIED")).upper().strip()
    if verdict not in _VERDICTS:
        verdict = "UNVERIFIED"
    try:
        confidence = max(0, min(100, int(data.get("confidence", 30))))
    except (ValueError, TypeError):
        confidence = 30
    reasoning = str(data.get("reasoning", "")).strip()
    evidence = []
    for idx in data.get("evidence") or []:
        try:
            i = int(idx)
            if 0 <= i < len(sources):
                s = sources[i]
                evidence.append({"title": s.get("title",""), "url": s.get("url",""), "snippet": s.get("snippet","")[:200]})
        except (ValueError, TypeError):
            pass
    if verdict == "SUPPORTED" and len(evidence) < 2:
        verdict = "UNVERIFIED"
        confidence = min(confidence, 40)
    return {"verdict": verdict, "confidence": confidence, "reasoning": reasoning, "evidence": evidence, "all_sources": [{"title": s.get("title",""), "url": s.get("url","")} for s in sources[:5]]}