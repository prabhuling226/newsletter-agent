"""Agent nodes: Gemini once, then Qwen 2.5 fallback + hybrid deterministic assembly."""
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from config import (
    get_llm,
    get_qwen_llm,
    pace_llm_call,
    MODEL_NAME,
    QWEN_MODEL,
    MAX_ARTICLES_IN_NEWSLETTER,
    MIN_QUALITY_SCORE,
    OUTPUTS_DIR,
)
from agent.tools import search_news, build_html, extract_json

_GEMINI_DISABLED = False
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_SEARCH_CANDIDATES = 12

# --- Relevance scoring keywords ---
_STRONG_AGENT_KEYWORDS = (
    "ai agent", "ai agents", "agentic", "multi-agent", "autonomous agent",
    "agent framework", "agent workflow", "agentic workflow", "tool use",
    "mcp", "model context protocol", "langgraph", "langchain", "crewai",
    "autogen", "agent builder", "agent platform", "openai", "anthropic",
    "claude", "gemini", "copilot", "agent sdk", "agents sdk",
)
_WEAK_AI_KEYWORDS = (
    "ai", "llm", "model", "artificial intelligence", "machine learning",
    "neural", "chatbot", "automation", "inference", "rag", "nvidia", "gpt",
)
_NOISE_KEYWORDS = (
    "earthquake", "senator", "bitcoin", "crypto", "stock", "weather",
    "celebrity", "sports", "photo", "image model", "camera", "film",
    "deportation", "politic",
)


def reset_gemini_circuit() -> None:
    global _GEMINI_DISABLED
    _GEMINI_DISABLED = False


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return None


def _invoke_llm(temperature: float, prompt: str, tag: str) -> str:
    """Gemini once → on failure switch to Qwen for the rest of this run."""
    global _GEMINI_DISABLED
    gemini_error: Exception | None = None

    if not _GEMINI_DISABLED:
        try:
            llm = get_llm(temperature=temperature)
            pace_llm_call()
            print(f"[{tag}] calling Gemini ({MODEL_NAME}) once...", flush=True)
            t0 = time.time()
            resp = llm.invoke(prompt)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            print(
                f"[{tag}] Gemini replied in {time.time() - t0:.1f}s ({len(content)} chars)",
                flush=True,
            )
            return content
        except Exception as exc:
            gemini_error = exc
            status = _extract_status_code(exc)
            print(
                f"[{tag}] Gemini failed (status={status}): {exc}. "
                f"Switching to Qwen ({QWEN_MODEL}) for this run.",
                flush=True,
            )
            _GEMINI_DISABLED = True

    try:
        qllm = get_qwen_llm(temperature=temperature)
        pace_llm_call()
        print(f"[{tag}] calling Qwen ({QWEN_MODEL})...", flush=True)
        t0 = time.time()
        resp = qllm.invoke(prompt)
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        print(
            f"[{tag}] Qwen replied in {time.time() - t0:.1f}s ({len(content)} chars)",
            flush=True,
        )
        return content
    except Exception as qwen_exc:
        raise RuntimeError(
            f"[{tag}] Both providers failed. "
            f"Gemini: {gemini_error!r} | Qwen: {qwen_exc!r}"
        ) from qwen_exc


# ==============================================================
# 1. PLANNER
# ==============================================================
def planner_node(state: dict) -> dict:
    goal = state["goal"]
    prompt = f"""You are the planning brain of an autonomous newsletter agent.
Produce a short plan and 2-3 focused news search queries for the goal below.

Goal: {goal}

Return JSON:
{{"plan": ["step 1", "step 2"], "search_queries": ["query 1", "query 2", "query 3"]}}

Queries must be news-style and include "AI agent" and company names where useful.
Output raw JSON only."""

    text = _invoke_llm(temperature=0.3, prompt=prompt, tag="planner")
    data = extract_json(text)
    if not isinstance(data, dict):
        data = {}

    plan = data.get("plan") or [
        "Search recent AI agent news",
        "Summarize top articles",
        "Write newsletter",
        "Critique and refine",
        "Send",
    ]

    raw_queries = data.get("search_queries") or []
    clean_queries = []
    for q in raw_queries:
        q = str(q).strip()
        low = q.lower()
        if q and ("ai" in low or "agent" in low):
            clean_queries.append(q)

    defaults = [
        "latest AI agent news 2026",
        "AI agents OpenAI Anthropic Google news",
        "agentic AI startup news",
    ]
    for d in defaults:
        if len(clean_queries) >= 3:
            break
        if d not in clean_queries:
            clean_queries.append(d)

    print(f"[planner] queries={clean_queries[:3]}", flush=True)
    return {"plan": plan, "search_queries": clean_queries[:3]}


# ==============================================================
# 2. RESEARCHER (multi-query + relevance ranking)
# ==============================================================
def _score_article(article: dict) -> int:
    title = (article.get("title") or "").lower()
    snippet = (article.get("snippet") or "").lower()
    text = f"{title} {snippet}"

    strong_hits = sum(1 for k in _STRONG_AGENT_KEYWORDS if k in text)
    weak_hits = sum(1 for k in _WEAK_AI_KEYWORDS if k in text)
    noise_hits = sum(1 for k in _NOISE_KEYWORDS if k in text)

    score = strong_hits * 4 + weak_hits * 1
    # Strong signal in title matters more
    if any(k in title for k in _STRONG_AGENT_KEYWORDS):
        score += 3
    # Pure noise without strong agent signal gets penalized
    if noise_hits and strong_hits == 0:
        score -= noise_hits * 4
    elif noise_hits:
        score -= noise_hits * 1

    # Recency bonus
    date_str = str(article.get("date") or "")
    if "2026" in date_str or "2025" in date_str:
        score += 1

    return score


def _is_relevant(article: dict) -> bool:
    text = f"{article.get('title', '')} {article.get('snippet', '')}".lower()
    has_strong = any(k in text for k in _STRONG_AGENT_KEYWORDS)
    weak_count = sum(1 for k in _WEAK_AI_KEYWORDS if k in text)
    has_noise = any(k in text for k in _NOISE_KEYWORDS)

    if has_noise and not has_strong:
        return False
    return has_strong or weak_count >= 2


def _normalize_url_key(url: str) -> str:
    try:
        p = urlparse(url)
        return f"{p.netloc}{p.path}".lower().rstrip("/")
    except Exception:
        return url.lower()


def researcher_node(state: dict) -> dict:
    queries = list(state.get("search_queries") or [])
    if not queries:
        queries = ["latest AI agent news 2026"]

    candidates: list[dict] = []
    seen: set[str] = set()

    # Run all queries (up to 3) and collect up to 12 unique candidates
    for q in queries[:3]:
        for r in search_news(q):
            key = _normalize_url_key(r["url"])
            if key in seen:
                continue
            seen.add(key)
            if not _is_relevant(r):
                continue
            r["_score"] = _score_article(r)
            candidates.append(r)
        if len(candidates) >= _MAX_SEARCH_CANDIDATES:
            break

    # Emergency fallback if too few
    if len(candidates) < MAX_ARTICLES_IN_NEWSLETTER:
        for r in search_news("latest AI agent news 2026"):
            key = _normalize_url_key(r["url"])
            if key in seen:
                continue
            seen.add(key)
            if _is_relevant(r):
                r["_score"] = _score_article(r)
                candidates.append(r)

    candidates.sort(key=lambda x: x.get("_score", 0), reverse=True)
    selected = candidates[:MAX_ARTICLES_IN_NEWSLETTER]

    for a in selected:
        a.pop("_score", None)

    print(
        f"[researcher] candidates={len(candidates)}, selected={len(selected)} "
        f"(scores={[ _score_article(a) for a in selected ]})",
        flush=True,
    )
    return {"articles": selected}


# ==============================================================
# 3. SUMMARIZER (strict factual prompt + snippet fallback)
# ==============================================================
def _clean_bullets(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned = []
    for ln in lines:
        ln = re.sub(r"^\s*[-*•]\s*", "", ln)
        if ln:
            cleaned.append(f"- {ln}")
    return "\n".join(cleaned[:2])


def summarizer_node(state: dict) -> dict:
    articles = state.get("articles") or []
    if not articles:
        print("[summarizer] no articles", flush=True)
        return {"summaries": []}

    articles = articles[:MAX_ARTICLES_IN_NEWSLETTER]
    print(
        f"[summarizer] batch-summarizing {len(articles)} articles in 1 call...",
        flush=True,
    )

    blocks = "\n\n".join(
        f"[{i}] Title: {a['title']}\nSnippet: {a['snippet'][:320]}"
        for i, a in enumerate(articles)
    )

    prompt = f"""Summarize each AI-agent news article into exactly 2 factual bullet points.
Use ONLY facts from the title and snippet. Never invent details, companies, or numbers.

{blocks}

Return JSON:
{{"summaries": [{{"index": 0, "summary": "- fact 1\\n- fact 2"}}, ...]}}

Output raw JSON only."""

    parsed_map: dict[int, str] = {}
    try:
        text = _invoke_llm(temperature=0.2, prompt=prompt, tag="summarizer")
        data = extract_json(text)
        if isinstance(data, dict) and isinstance(data.get("summaries"), list):
            for item in data["summaries"]:
                if isinstance(item, dict) and "index" in item:
                    try:
                        idx = int(item["index"])
                        bullets = _clean_bullets(str(item.get("summary", "")))
                        if len(bullets) >= 10:
                            parsed_map[idx] = bullets
                    except (ValueError, TypeError):
                        pass
    except Exception as e:
        print(f"[summarizer] failed, using snippet fallback: {e}", flush=True)

    summaries = []
    for i, a in enumerate(articles):
        summary = parsed_map.get(i) or f"- {a['snippet'][:260]}"
        summaries.append({
            "title": a["title"],
            "url": a["url"],
            "source": a.get("source", "") or _domain(a["url"]),
            "date": a.get("date", ""),
            "summary": summary,
        })

    return {"summaries": summaries}


def _domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.replace("www.", "")
    except Exception:
        return ""


# ==============================================================
# 4. WRITER (LLM writes short parts; Python assembles Markdown)
# ==============================================================
def _parse_kv_block(text: str) -> dict:
    """Parse simple key: value lines like SUBJECT:, TITLE:, INTRO:, CLOSING:."""
    out = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^\s*(SUBJECT|TITLE|INTRO|CLOSING)\s*:\s*(.*)$", line, re.I)
        if m:
            current = m.group(1).upper()
            out[current] = m.group(2).strip()
        elif current and line.strip():
            out[current] += " " + line.strip()

    # Fallback: JSON output
    if not out:
        data = extract_json(text)
        if isinstance(data, dict):
            for k in ("subject", "title", "intro", "closing"):
                if data.get(k):
                    out[k.upper()] = str(data[k]).strip()
    return out


def _assemble_markdown(title: str, intro: str, summaries: list[dict], closing: str) -> str:
    lines = [f"# {title.strip()}", "", intro.strip(), ""]

    for s in summaries:
        lines.append(f"## {s['title'].strip()}")
        source_label = s.get("source") or _domain(s["url"]) or "Source"
        date_bit = f" — {s['date']}" if s.get("date") else ""
        lines.append(f"**Source:** [{source_label}]({s['url']}){date_bit}")
        lines.append("")
        lines.append(s["summary"].strip())
        lines.append("")

    lines.append("## That's a wrap")
    lines.append("")
    lines.append(closing.strip())
    return "\n".join(lines).strip() + "\n"


def writer_node(state: dict) -> dict:
    summaries = state.get("summaries") or []
    critique = state.get("critique") or ""
    revision_count = state.get("revision_count", 0)

    if not summaries:
        return {
            "subject": "AI Agent Weekly — (no articles found)",
            "draft_markdown": "# AI Agent Weekly\n\n_No articles could be retrieved._",
            "revision_count": revision_count + 1,
        }

    titles = "\n".join(f"- {s['title']}" for s in summaries)
    revision_note = ""
    if critique and revision_count > 0:
        revision_note = f"\nPrevious critique (address this):\n{critique}\n"

    prompt = f"""You write short newsletter parts. Return plain key:value lines ONLY.

Goal: {state['goal']}
Articles covered:
{titles}
{revision_note}
Output format exactly:
SUBJECT: <short email subject under 80 chars>
TITLE: <newsletter title without #>
INTRO: <2-3 sentence intro>
CLOSING: <1-2 sentence "That's a wrap" closing>
"""

    text = _invoke_llm(temperature=0.4, prompt=prompt, tag="writer")
    kv = _parse_kv_block(text)

    subject = kv.get("SUBJECT") or "AI Agent Weekly"
    title = kv.get("TITLE") or subject
    intro = kv.get("INTRO") or (
        f"This week's edition covers {len(summaries)} notable developments in AI agents, "
        f"including updates from {summaries[0]['source']} and more."
    )
    closing = kv.get("CLOSING") or (
        "That's all for this week. Stay tuned for next week's AI agent updates."
    )

    subject = subject[:78].rstrip()
    body = _assemble_markdown(title, intro, summaries, closing)

    return {
        "subject": subject,
        "draft_markdown": body,
        "revision_count": revision_count + 1,
    }


# ==============================================================
# 5. CRITIC (deterministic structure + LLM relevance, calibrated)
# ==============================================================
def _structural_score(state: dict, draft: str) -> tuple[float, list[str]]:
    issues = []
    score = 0.0

    subject = (state.get("subject") or "").strip()
    summaries = state.get("summaries") or []

    if subject and subject != "AI Agent Weekly":
        score += 1.0
    else:
        issues.append("weak/missing subject line")

    if draft.startswith("# "):
        score += 1.0
    else:
        issues.append("missing H1 title")

    h2_count = len(re.findall(r"^## ", draft, re.M))
    article_h2 = max(0, h2_count - 1)  # exclude "That's a wrap"
    if article_h2 >= 5:
        score += 2.5
    elif article_h2 >= 4:
        score += 1.5
    else:
        score += 0.5
        issues.append(f"only {article_h2} article sections")

    link_count = len(re.findall(r"\[[^\]]+\]\(https?://[^)]+\)", draft))
    if link_count >= min(5, len(summaries)):
        score += 2.5
    elif link_count >= 3:
        score += 1.5
        issues.append("some source links missing")
    else:
        issues.append("missing source links")

    if "That's a wrap" in draft or "wrap" in draft.lower():
        score += 1.0
    else:
        issues.append("missing closing section")

    if len(draft) >= 800:
        score += 1.5
    else:
        score += 0.5
        issues.append("draft is short")

    return min(score, 10.0), issues


def critic_node(state: dict) -> dict:
    draft = state.get("draft_markdown", "")
    goal = state["goal"]
    summaries = state.get("summaries") or []

    struct_score, struct_issues = _structural_score(state, draft)

    prompt = f"""You are a newsletter editor. Rate only how relevant and useful the draft is.
Score 0-10:
- 8-9 = all/most articles relevant to AI agents, clear writing
- 6-7 = mostly relevant, minor issues
- 4-5 = several irrelevant articles or unclear writing
- 0-3 = mostly off-topic

Goal: {goal}
Article count: {len(summaries)}

Draft:
---
{draft[:5500]}
---

Return JSON:
{{"score": <integer 0-10>, "critique": "<1-2 sentences of specific improvements>"}}
Output raw JSON only."""

    text = _invoke_llm(temperature=0.1, prompt=prompt, tag="critic")
    data = extract_json(text)
    if not isinstance(data, dict):
        data = {}

    try:
        relevance = int(data.get("score", 7))
    except (ValueError, TypeError):
        relevance = 7
    relevance = max(0, min(10, relevance))

    final_score = round(0.6 * struct_score + 0.4 * relevance)
    critique_parts = []
    if data.get("critique"):
        critique_parts.append(str(data["critique"]).strip())
    if struct_issues:
        critique_parts.append("Structural issues: " + "; ".join(struct_issues) + ".")
    critique = " ".join(critique_parts) or "Draft looks acceptable."

    print(
        f"[critic] structural={struct_score:.1f}/10, relevance={relevance}/10 "
        f"-> final={final_score}/10",
        flush=True,
    )
    return {"score": final_score, "critique": critique}


# ==============================================================
# 6. HTML GENERATOR
# ==============================================================
def html_node(state: dict) -> dict:
    subject = state.get("subject", "AI Agent Weekly")
    body = state.get("draft_markdown", "")
    return {"draft_html": build_html(subject, body)}


# ==============================================================
# 7. SENDER (simulated)
# ==============================================================
def sender_node(state: dict) -> dict:
    Path(OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(OUTPUTS_DIR, f"newsletter_{timestamp}")

    subject = state.get("subject", "AI Agent Weekly")
    body = state.get("draft_markdown", "")
    html = state.get("draft_html", "")

    with open(f"{base}.html", "w", encoding="utf-8") as f:
        f.write(html)
    with open(f"{base}.md", "w", encoding="utf-8") as f:
        f.write(f"# Subject: {subject}\n\n{body}")

    print("=" * 64, flush=True)
    print("SIMULATED EMAIL SENT", flush=True)
    print(f"   Subject : {subject}", flush=True)
    print(f"   HTML    : {base}.html", flush=True)
    print(f"   MD      : {base}.md", flush=True)
    print("=" * 64, flush=True)

    return {"final_output": f"{base}.html", "approved": True}