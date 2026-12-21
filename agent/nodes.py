"""Agent nodes: topic-agnostic, Gemini once + Qwen fallback, batched summarizer, hybrid critic."""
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
    OLLAMA_LOCK,
    MODEL_NAME,
    QWEN_MODEL,
    QWEN_FAST_MODEL,
    MAX_ARTICLES_IN_NEWSLETTER,
    MIN_QUALITY_SCORE,
    OUTPUTS_DIR,
    CURRENT_YEAR,
    CURRENT_DATE,
)
from agent.tools import search_news, build_html, extract_json

_GEMINI_DISABLED = False
_GEMINI_COOLDOWN_UNTIL = 0.0
_MAX_SEARCH_CANDIDATES = 12

_STRONG_AI_KEYWORDS = (
    "ai agent", "ai agents", "agentic", "multi-agent", "autonomous agent",
    "agent framework", "agent workflow", "agentic workflow", "tool use",
    "mcp", "model context protocol", "langgraph", "langchain", "crewai",
    "autogen", "agent builder", "agent platform", "openai", "anthropic",
    "claude", "gemini", "copilot", "agent sdk", "agents sdk", "llm",
)
_WEAK_AI_KEYWORDS = (
    "ai", "model", "artificial intelligence", "machine learning",
    "neural", "chatbot", "automation", "inference", "rag", "nvidia", "gpt",
)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "by", "for", "with", "and", "or", "but",
    "that", "this", "these", "those", "it", "its", "as", "from", "about",
    "create", "weekly", "newsletter", "news", "latest", "send", "our",
    "subscribers", "preferred", "topics", "tone", "avoid", "cover",
    "articles", "article", "please", "give", "me", "some", "recent",
    "today", "what", "whats", "what's", "update", "updates", "new",
    "professional", "casual", "technical", "concise", "crypto", "celebrity",
    "tell", "show", "get", "want", "need", "find", "look", "search",
    "about", "on", "in", "for", "and", "or", "with",
}


def reset_gemini_circuit() -> None:
    global _GEMINI_DISABLED
    _GEMINI_DISABLED = False


def _gemini_available() -> bool:
    return (not _GEMINI_DISABLED) and time.time() >= _GEMINI_COOLDOWN_UNTIL


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return None


def _parse_retry_seconds(exc: Exception) -> float | None:
    text = str(exc)
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text)
    if m:
        return float(m.group(1))
    m = re.search(r"retry in\s+(\d+)h(\d+)m", text, re.I)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", text, re.I)
    if m:
        return float(m.group(1))
    return None


def _invoke_llm(
    temperature: float,
    prompt: str,
    tag: str,
    fast: bool = False,
    max_tokens: int | None = None,
) -> str:
    """Gemini once if available; else Qwen under single Ollama lock with token cap."""
    global _GEMINI_DISABLED, _GEMINI_COOLDOWN_UNTIL
    gemini_error: Exception | None = None

    if _gemini_available():
        try:
            llm = get_llm(temperature=temperature)
            pace_llm_call()
            print(f"[{tag}] calling Gemini ({MODEL_NAME}) once...", flush=True)
            t0 = time.time()
            resp = llm.invoke(prompt)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            print(f"[{tag}] Gemini replied in {time.time() - t0:.1f}s ({len(content)} chars)", flush=True)
            return content
        except Exception as exc:
            gemini_error = exc
            status = _extract_status_code(exc)
            delay = _parse_retry_seconds(exc) or 60.0
            delay = min(max(delay, 5.0), 3600.0)
            _GEMINI_COOLDOWN_UNTIL = time.time() + delay
            _GEMINI_DISABLED = True
            print(
                f"[{tag}] Gemini failed (status={status}). Cooldown {delay:.0f}s; switching to Qwen.",
                flush=True,
            )

    with OLLAMA_LOCK:
        try:
            model_label = QWEN_FAST_MODEL if fast else QWEN_MODEL
            qllm = get_qwen_llm(
                temperature=temperature,
                fast=fast,
                num_predict=max_tokens,
            )
            pace_llm_call()
            print(f"[{tag}] calling Qwen ({model_label})...", flush=True)
            t0 = time.time()
            resp = qllm.invoke(prompt)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            print(f"[{tag}] Qwen replied in {time.time() - t0:.1f}s ({len(content)} chars)", flush=True)
            return content
        except Exception as qwen_exc:
            raise RuntimeError(
                f"[{tag}] Both providers failed. "
                f"Gemini: {gemini_error!r} | Qwen: {qwen_exc!r}. "
                f"Ensure Ollama is running and `{QWEN_MODEL}` is installed."
            ) from qwen_exc


def _detect_ai_focus(text: str) -> bool:
    low = (text or "").lower()
    ai_terms = (
        "ai agent", "ai agents", "agentic", "llm", "langgraph",
        "langchain", "openai", "anthropic", "gemini", "claude",
        "copilot", "autonomous agent", "agent framework", "mcp",
        "artificial intelligence", "machine learning",
    )
    return any(t in low for t in ai_terms)


def _extract_keywords(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _normalize_url_key(url: str) -> str:
    try:
        p = urlparse(url)
        return f"{p.netloc}{p.path}".lower().rstrip("/")
    except Exception:
        return url.lower()


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def _extract_year(date_str: str) -> int | None:
    m = re.search(r"(20\d{2})", str(date_str or ""))
    return int(m.group(1)) if m else None


def _is_too_old(date_str: str, max_age_years: int = 2) -> bool:
    y = _extract_year(date_str)
    if y is None:
        return False
    try:
        cy = int(CURRENT_YEAR)
    except ValueError:
        cy = 2026
    return y < cy - max_age_years


# ==============================================================
# 1. PLANNER
# ==============================================================
def planner_node(state: dict) -> dict:
    goal = state["goal"]
    ai_focus = _detect_ai_focus(goal)

    prompt = f"""Plan a short newsletter research step.

Current date: {CURRENT_DATE} (year {CURRENT_YEAR}).
Goal: {goal}

Return JSON:
{{"plan": ["step 1", "step 2"], "search_queries": ["q1", "q2"]}}

Rules:
- Queries must be short, news-style, and focused on the goal's topics.
- Use current year only if a year is needed. Do NOT invent old years like 2023.
- {"Focus queries on AI agents, OpenAI, Anthropic, Google, agent frameworks." if ai_focus else "Do NOT inject 'AI agent' unless the goal asks for it. Use the exact topics from the goal."}
- Raw JSON only."""

    text = _invoke_llm(0.3, prompt, "planner", fast=True, max_tokens=140)
    data = extract_json(text)
    if not isinstance(data, dict):
        data = {}

    plan = data.get("plan") or [
        "Search relevant recent news",
        "Summarize top articles",
        "Write newsletter",
        "Critique and send",
    ]

    raw_queries = data.get("search_queries") or []
    clean_queries = []
    for q in raw_queries:
        q = str(q).strip()
        if not q:
            continue
        # Strip stale years invented by small model
        q = re.sub(r"\b(20[0-2][0-5])\b", CURRENT_YEAR, q)
        if ai_focus and not ("ai" in q.lower() or "agent" in q.lower()):
            continue
        if not ai_focus and "ai agent" in q.lower() and "ai agent" not in goal.lower():
            continue
        clean_queries.append(q)

    if not clean_queries:
        if ai_focus:
            defaults = [
                f"latest AI agent news {CURRENT_YEAR}",
                "AI agents OpenAI Anthropic Google news",
            ]
        else:
            kws = _extract_keywords(goal)
            topic = " ".join(kws[:4]) if kws else "latest news"
            defaults = [f"{topic} news {CURRENT_YEAR}", f"{topic} latest updates"]
        for d in defaults:
            if len(clean_queries) >= 2:
                break
            if d not in clean_queries:
                clean_queries.append(d)

    print(f"[planner] ai_focus={ai_focus} queries={clean_queries[:2]}", flush=True)
    return {"plan": plan, "search_queries": clean_queries[:2]}


# ==============================================================
# 2. RESEARCHER (topic-aware, no AI bias)
# ==============================================================
def _score_article(article: dict, topic_terms: list[str], ai_focus: bool) -> int:
    title = (article.get("title") or "").lower()
    snippet = (article.get("snippet") or "").lower()
    text = f"{title} {snippet}"
    score = 0

    if ai_focus:
        strong_hits = sum(1 for k in _STRONG_AI_KEYWORDS if k in text)
        weak_hits = sum(1 for k in _WEAK_AI_KEYWORDS if k in text)
        score += strong_hits * 4 + weak_hits
        if any(k in title for k in _STRONG_AI_KEYWORDS):
            score += 3
    else:
        hits = sum(1 for k in topic_terms if k in text)
        score += hits * 4
        if any(k in title for k in topic_terms):
            score += 3

    y = _extract_year(article.get("date", ""))
    try:
        cy = int(CURRENT_YEAR)
    except ValueError:
        cy = 2026
    if y is not None:
        if y >= cy - 1:
            score += 2
        elif y == cy - 2:
            score += 1
        elif y < cy - 2:
            score -= 6

    return score


def _is_relevant(article: dict, topic_terms: list[str], ai_focus: bool) -> bool:
    if _is_too_old(article.get("date", ""), max_age_years=2):
        return False

    text = f"{article.get('title', '')} {article.get('snippet', '')}".lower()
    if ai_focus:
        has_strong = any(k in text for k in _STRONG_AI_KEYWORDS)
        weak_count = sum(1 for k in _WEAK_AI_KEYWORDS if k in text)
        return has_strong or weak_count >= 2

    if not topic_terms:
        return True
    return any(term in text for term in topic_terms)


def researcher_node(state: dict) -> dict:
    goal = state.get("goal", "")
    queries = list(state.get("search_queries") or [])
    ai_focus = _detect_ai_focus(" ".join([goal] + queries))

    if ai_focus:
        topic_terms = ["ai", "agent", "agents", "llm", "model", "openai", "anthropic", "gemini"]
    else:
        kws = _extract_keywords(goal)
        for q in queries:
            kws.extend(_extract_keywords(q))
        seen = set()
        topic_terms = []
        for k in kws:
            if k not in seen:
                seen.add(k)
                topic_terms.append(k)
        topic_terms = topic_terms[:8]

    if not queries:
        if ai_focus:
            queries = [f"latest AI agent news {CURRENT_YEAR}"]
        else:
            queries = [f"{' '.join(topic_terms[:3])} news {CURRENT_YEAR}"]

    candidates: list[dict] = []
    seen_urls: set[str] = set()

    for q in queries[:2]:
        for r in search_news(q):
            key = _normalize_url_key(r["url"])
            if key in seen_urls:
                continue
            seen_urls.add(key)
            if not _is_relevant(r, topic_terms, ai_focus):
                continue
            r["_score"] = _score_article(r, topic_terms, ai_focus)
            candidates.append(r)
        if len(candidates) >= _MAX_SEARCH_CANDIDATES:
            break

    if len(candidates) < MAX_ARTICLES_IN_NEWSLETTER:
        if ai_focus:
            fb = f"latest AI agent news {CURRENT_YEAR}"
        else:
            fb = f"{' '.join(topic_terms[:3])} news {CURRENT_YEAR}"
        for r in search_news(fb):
            key = _normalize_url_key(r["url"])
            if key in seen_urls:
                continue
            seen_urls.add(key)
            if _is_relevant(r, topic_terms, ai_focus):
                r["_score"] = _score_article(r, topic_terms, ai_focus)
                candidates.append(r)

    candidates.sort(key=lambda x: x.get("_score", 0), reverse=True)
    selected = candidates[:MAX_ARTICLES_IN_NEWSLETTER]
    for a in selected:
        a.pop("_score", None)

    print(
        f"[researcher] ai_focus={ai_focus} candidates={len(candidates)} selected={len(selected)}",
        flush=True,
    )
    return {"articles": selected}


# ==============================================================
# 3. SUMMARIZER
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
        return {"summaries": []}

    articles = articles[:MAX_ARTICLES_IN_NEWSLETTER]
    print(f"[summarizer] batch-summarizing {len(articles)} articles in 1 call...", flush=True)

    blocks = "\n\n".join(
        f"[{i}] {a['title']}\n{a['snippet'][:220]}"
        for i, a in enumerate(articles)
    )

    prompt = f"""Summarize each news article into exactly 2 factual bullet points.
Use ONLY facts from title/snippet. Never invent details.
Current year: {CURRENT_YEAR}.

{blocks}

Return JSON:
{{"summaries": [{{"index": 0, "summary": "- fact 1\\n- fact 2"}}, ...]}}
Raw JSON only."""

    parsed_map: dict[int, str] = {}
    try:
        text = _invoke_llm(0.2, prompt, "summarizer", fast=False, max_tokens=420)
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
        print(f"[summarizer] failed, snippet fallback: {e}", flush=True)

    summaries = []
    for i, a in enumerate(articles):
        summaries.append({
            "title": a["title"],
            "url": a["url"],
            "source": a.get("source", "") or _domain(a["url"]),
            "date": a.get("date", ""),
            "summary": parsed_map.get(i) or f"- {a['snippet'][:220]}",
        })
    return {"summaries": summaries}


# ==============================================================
# 4. WRITER
# ==============================================================
def _parse_kv_block(text: str) -> dict:
    out = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^\s*(SUBJECT|TITLE|INTRO|CLOSING)\s*:\s*(.*)$", line, re.I)
        if m:
            current = m.group(1).upper()
            out[current] = m.group(2).strip()
        elif current and line.strip():
            out[current] += " " + line.strip()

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
            "subject": "Weekly Newsletter — (no articles found)",
            "draft_markdown": "# Weekly Newsletter\n\n_No articles could be retrieved._",
            "revision_count": revision_count + 1,
        }

    titles = "\n".join(f"- {s['title']}" for s in summaries[:6])
    revision_note = f"\nCritique to fix:\n{critique}\n" if critique and revision_count > 0 else ""

    prompt = f"""Return plain key:value lines only for a newsletter.

Goal: {state['goal']}
Articles:
{titles}
{revision_note}
SUBJECT: <short subject line under 80 chars>
TITLE: <newsletter title without #>
INTRO: <2 sentence intro>
CLOSING: <1 sentence "That's a wrap">"""

    text = _invoke_llm(0.4, prompt, "writer", fast=False, max_tokens=200)
    kv = _parse_kv_block(text)

    subject = kv.get("SUBJECT") or "Weekly Newsletter"
    title = kv.get("TITLE") or subject
    intro = kv.get("INTRO") or f"This week covers {len(summaries)} notable developments."
    closing = kv.get("CLOSING") or "That's all for this week."

    return {
        "subject": subject[:78].rstrip(),
        "draft_markdown": _assemble_markdown(title, intro, summaries, closing),
        "revision_count": revision_count + 1,
    }


# ==============================================================
# 5. CRITIC (hybrid, fast)
# ==============================================================
def _structural_score(state: dict, draft: str) -> tuple[float, list[str]]:
    issues = []
    score = 0.0
    subject = (state.get("subject") or "").strip()
    summaries = state.get("summaries") or []

    if subject and subject != "Weekly Newsletter":
        score += 1.0
    else:
        issues.append("weak/missing subject line")

    if draft.startswith("# "):
        score += 1.0
    else:
        issues.append("missing H1 title")

    h2_count = len(re.findall(r"^## ", draft, re.M))
    article_h2 = max(0, h2_count - 1)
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

    if "wrap" in draft.lower():
        score += 1.0
    else:
        issues.append("missing closing section")

    if len(draft) >= 700:
        score += 1.5
    else:
        score += 0.5
        issues.append("draft is short")

    return min(score, 10.0), issues


def critic_node(state: dict) -> dict:
    draft = state.get("draft_markdown", "")
    summaries = state.get("summaries") or []
    struct_score, struct_issues = _structural_score(state, draft)

    titles = "\n".join(f"- {s.get('title', '')}" for s in summaries[:5])
    prompt = f"""Rate newsletter relevance 0-10 for the goal.

Goal: {state['goal']}
Articles:
{titles}
Excerpt:
{draft[:1200]}

Return JSON: {{"score": <0-10>, "critique": "<1 sentence>"}}
Raw JSON only."""

    text = _invoke_llm(0.1, prompt, "critic", fast=True, max_tokens=110)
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
        critique_parts.append("Structural: " + "; ".join(struct_issues) + ".")
    critique = " ".join(critique_parts) or "Draft looks acceptable."

    print(
        f"[critic] structural={struct_score:.1f} relevance={relevance} final={final_score}",
        flush=True,
    )
    return {"score": final_score, "critique": critique}


# ==============================================================
# 6. HTML GENERATOR
# ==============================================================
def html_node(state: dict) -> dict:
    subject = state.get("subject", "Weekly Newsletter")
    body = state.get("draft_markdown", "")
    return {"draft_html": build_html(subject, body)}


# ==============================================================
# 7. SENDER
# ==============================================================
def sender_node(state: dict) -> dict:
    Path(OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(OUTPUTS_DIR, f"newsletter_{timestamp}")

    subject = state.get("subject", "Weekly Newsletter")
    body = state.get("draft_markdown", "")
    html = state.get("draft_html", "")

    with open(f"{base}.html", "w", encoding="utf-8") as f:
        f.write(html)
    with open(f"{base}.md", "w", encoding="utf-8") as f:
        f.write(f"# Subject: {subject}\n\n{body}")

    try:
        from agent.memory import append_history

        summaries = state.get("summaries") or []
        append_history({
            "subject": subject,
            "score": state.get("score", 0),
            "articles": [
                {"title": s.get("title", ""), "url": s.get("url", "")}
                for s in summaries
            ],
            "html_path": f"{base}.html",
            "md_path": f"{base}.md",
            "goal": state.get("goal", ""),
        })
    except Exception as e:
        print(f"[sender] history append failed: {e}", flush=True)

    print("=" * 64, flush=True)
    print("SIMULATED EMAIL SENT", flush=True)
    print(f"   Subject : {subject}", flush=True)
    print(f"   HTML    : {base}.html", flush=True)
    print(f"   MD      : {base}.md", flush=True)
    print("=" * 64, flush=True)

    return {"final_output": f"{base}.html", "approved": True}