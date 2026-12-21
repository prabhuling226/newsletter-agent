"""Cross-source fact-checker with honest verdict taxonomy."""
import re

from agent.nodes import _invoke_llm
from agent.tools import extract_json, search_news

_VERDICTS = ("SUPPORTED", "DISPUTED", "UNVERIFIED", "OPINION")

_FC_PROMPT = """You are a careful fact-checker. Evaluate the CLAIM using ONLY the SOURCES below.

CLAIM:
{claim}

SOURCES:
{sources}

Rules:
- SUPPORTED  : at least 2 independent sources back the claim
- DISPUTED   : sources contradict the claim
- UNVERIFIED : sources don't cover the claim, or only 1 weakly related source
- OPINION    : the claim is an opinion or prediction, not a verifiable fact

Return JSON only:
{{
  "verdict": "SUPPORTED | DISPUTED | UNVERIFIED | OPINION",
  "confidence": <integer 0-100>,
  "reasoning": "1-2 sentences citing source indices",
  "evidence": [<source indices used>]
}}"""


def _keywords_from_claim(claim: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", claim)
    stop = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "on", "at", "by", "for", "with", "and", "or", "but",
        "that", "this", "these", "those", "it", "its", "as", "from", "about",
    }
    meaningful = [w for w in words if w.lower() not in stop]
    return " ".join(meaningful[:8])


def _format_sources(sources: list[dict]) -> str:
    lines = []
    for i, s in enumerate(sources):
        lines.append(
            f"[{i}] {s.get('title','')}\n"
            f"    {s.get('snippet','')[:280]}\n"
            f"    URL: {s.get('url','')}"
        )
    return "\n\n".join(lines)


def check_claim(claim: str) -> dict:
    claim = (claim or "").strip()
    if not claim:
        return {
            "verdict": "UNVERIFIED",
            "confidence": 0,
            "reasoning": "No claim provided.",
            "evidence": [],
            "all_sources": [],
        }

    query = _keywords_from_claim(claim)
    sources = []
    try:
        sources = search_news(query, max_results=5)
    except Exception as e:
        print(f"[factcheck] search failed: {e}", flush=True)

    if not sources:
        return {
            "verdict": "UNVERIFIED",
            "confidence": 10,
            "reasoning": "No corroborating sources were found for this claim.",
            "evidence": [],
            "all_sources": [],
        }

    prompt = _FC_PROMPT.format(claim=claim, sources=_format_sources(sources))
    text = _invoke_llm(0.1, prompt, "factcheck", fast=True, max_tokens=160)
    data = extract_json(text)
    if not isinstance(data, dict):
        return {
            "verdict": "UNVERIFIED",
            "confidence": 20,
            "reasoning": "Model output could not be parsed.",
            "evidence": [],
            "all_sources": [{"title": s.get("title", ""), "url": s.get("url", "")}
                            for s in sources[:5]],
        }

    verdict = str(data.get("verdict", "UNVERIFIED")).upper().strip()
    if verdict not in _VERDICTS:
        verdict = "UNVERIFIED"

    try:
        confidence = max(0, min(100, int(data.get("confidence", 30))))
    except (ValueError, TypeError):
        confidence = 30

    reasoning = str(data.get("reasoning", "")).strip()

    evidence = []
    ev_indices = data.get("evidence") or []
    if isinstance(ev_indices, list):
        for idx in ev_indices:
            try:
                i = int(idx)
                if 0 <= i < len(sources):
                    s = sources[i]
                    evidence.append({
                        "title": s.get("title", ""),
                        "url": s.get("url", ""),
                        "snippet": s.get("snippet", "")[:200],
                    })
            except (ValueError, TypeError):
                pass

    if verdict == "SUPPORTED" and len(evidence) < 2:
        verdict = "UNVERIFIED"
        confidence = min(confidence, 40)
        if "only" not in reasoning.lower():
            reasoning = (reasoning + " Only one corroborating source found.").strip()

    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasoning": reasoning,
        "evidence": evidence,
        "all_sources": [{"title": s.get("title", ""), "url": s.get("url", "")}
                        for s in sources[:5]],
    }