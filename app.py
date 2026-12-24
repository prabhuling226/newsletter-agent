"""Streamlit chat UI — clean, no technical noise, Groq fallback safe."""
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

import json
import re

import streamlit as st

from config import CURRENT_YEAR, MIN_QUALITY_SCORE
from agent.graph import (
    run_newsletter_agent,
    resume_newsletter_agent_hitl,
)
from agent.memory import (
    load_preferences,
    save_preferences,
    prefs_to_goal_suffix,
    update_preferences,
)
from agent.router import classify_intent
from agent.qa import answer_question
from agent.factcheck import check_claim
from agent.story import tell_story
from agent.tools import search_news, extract_json, url_domain
from agent.nodes import _invoke_llm
from agent.security import sanitize_goal, sanitize_error_for_ui
from agent import cache as response_cache

st.set_page_config(
    page_title="AI Newsletter Agent",
    page_icon="📰",
    layout="wide",
)

# ---------------------------------------------------------------
# Session state
# ---------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "preferences" not in st.session_state:
    st.session_state.preferences = load_preferences()
if "context_articles" not in st.session_state:
    st.session_state.context_articles = []
if "hitl_mode" not in st.session_state:
    st.session_state.hitl_mode = False
if "running" not in st.session_state:
    st.session_state.running = False
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ---------------------------------------------------------------
# Sidebar — clean
# ---------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "Execution Mode",
        ["🤖 Fully Autonomous", "👤 Human-in-the-Loop"],
        key="mode_radio",
        disabled=st.session_state.running,
        help="HITL pauses before sending so you can review the draft.",
    )
    st.session_state.hitl_mode = mode.startswith("👤")

    st.divider()
    st.subheader("🎯 Preferences")
    prefs = st.session_state.preferences
    tone_options = ["professional", "casual", "technical", "concise"]
    current_tone = prefs.get("tone", "professional")
    tone_idx = tone_options.index(current_tone) if current_tone in tone_options else 0

    with st.form("prefs_form"):
        topics_str = st.text_input(
            "Topics (comma separated)",
            value=", ".join(prefs.get("topics", [])),
            disabled=st.session_state.running,
        )
        tone = st.selectbox(
            "Tone", tone_options, index=tone_idx, disabled=st.session_state.running
        )
        avoid_str = st.text_input(
            "Avoid (comma separated)",
            value=", ".join(prefs.get("avoid", [])),
            disabled=st.session_state.running,
        )
        max_articles = st.slider(
            "Max articles per newsletter",
            min_value=3, max_value=10,
            value=int(prefs.get("max_articles", 5)),
            disabled=st.session_state.running,
        )
        if st.form_submit_button(
            "💾 Save preferences",
            use_container_width=True,
            disabled=st.session_state.running,
        ):
            new_prefs = {
                "topics": [t.strip() for t in topics_str.split(",") if t.strip()],
                "tone": tone,
                "avoid": [a.strip() for a in avoid_str.split(",") if a.strip()],
                "max_articles": int(max_articles),
            }
            st.session_state.preferences = save_preferences(new_prefs)
            st.success("Preferences saved.")

    st.divider()
    if st.button(
        "🔄 New Chat", use_container_width=True, disabled=st.session_state.running
    ):
        st.session_state.messages = []
        st.session_state.context_articles = []
        st.rerun()

st.title("📰 AI Newsletter Agent")
st.caption("Ask for the weekly newsletter, today's news, or chat about any topic.")


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def _queue_prompt(prompt: str):
    if st.session_state.running:
        st.warning("Please wait — still working.")
        return
    cleaned, injection = sanitize_goal(prompt)
    if injection:
        st.warning("That message looks like a prompt-injection attempt.")
    if not cleaned:
        return
    st.session_state.pending_prompt = cleaned


def _build_effective_goal(prompt: str, prefs: dict) -> str:
    low = (prompt or "").lower()
    explicit_topic = bool(
        re.search(
            r"\b(ai|agent|agents|llm|openai|anthropic|gemini|claude|crypto|bitcoin|"
            r"politics|political|weather|health|india|indian|stock|market|sports|"
            r"business|tech|technology|science|cyber|security|economy|finance)\b",
            low,
        )
    )
    parts = [prompt.strip()]
    if not explicit_topic and prefs.get("topics"):
        parts.append("Preferred topics: " + ", ".join(prefs["topics"]) + ".")
    suffix = prefs_to_goal_suffix(prefs)
    if suffix:
        parts.append(suffix)
    return " ".join(parts).strip()


_TOPIC_STOP = {
    "give", "me", "some", "any", "please", "get", "show", "tell", "find",
    "i", "you", "we", "can", "could", "would", "should", "do", "does", "did",
    "have", "has", "want", "need", "look", "search", "cool", "hey", "hi",
    "hello", "ok", "okay", "now", "check", "abut", "about", "whats", "what's",
    "whast", "what", "recent", "latest", "today", "current", "right",
    "top", "new", "news", "headlines", "headline", "update", "updates",
    "happening", "trending", "on", "with", "regarding", "of", "for", "and",
    "or", "in", "is", "are", "to", "the", "a", "an",
}


def _clean_topic_words(prompt: str) -> str:
    low = (prompt or "").lower()
    words = [
        w for w in re.findall(r"[A-Za-z0-9]+", low)
        if w not in _TOPIC_STOP and len(w) > 1
    ]
    typo_map = {"polictics": "politics", "polotics": "politics", "crypo": "crypto"}
    words = [typo_map.get(w, w) for w in words]
    return " ".join(words[:6]).strip()


def _extract_topic_query(prompt: str, prefs: dict) -> tuple[str, str]:
    topic = _clean_topic_words(prompt)
    if not topic:
        pref_topics = [t.strip() for t in prefs.get("topics", []) if t.strip()]
        default_ai = {"AI agents", "AI agent frameworks", "LLM tooling"}
        if pref_topics and not set(pref_topics).issubset(default_ai):
            topic = " ".join(pref_topics[:3])
            return f"{topic} news {CURRENT_YEAR}", f"Latest news on {topic}"
        return f"latest AI agent news {CURRENT_YEAR}", "Today's top AI agent news"
    return f"{topic} news {CURRENT_YEAR}", f"Latest news on {topic}"


def _render_article_cards(articles: list[dict]):
    for a in articles:
        title = a.get("title", "Untitled")
        url = a.get("url", "")
        snippet = (a.get("snippet") or "").strip()
        source = a.get("source") or url_domain(url) or "Source"
        date_str = (a.get("date") or "").strip()
        with st.container(border=True):
            if url:
                st.markdown(f"**[{title}]({url})**")
            else:
                st.markdown(f"**{title}**")
            meta_bits = [source]
            if date_str:
                meta_bits.append(date_str)
            st.caption(" · ".join(meta_bits))
            if snippet:
                desc = snippet if len(snippet) <= 300 else snippet[:297].rstrip() + "..."
                st.write(desc)


def _process_prompt(prompt: str, status=None) -> dict:
    has_context = bool(st.session_state.context_articles)
    routing = classify_intent(prompt, has_context=has_context)
    intent = routing["intent"]
    print(f"[chat] intent={intent} prompt={prompt[:60]!r}", flush=True)

    if intent == "newsletter":
        return _do_newsletter(prompt, status)
    if intent == "search_today":
        return _do_search_today(prompt)
    if intent == "qa":
        return _do_qa(prompt)
    if intent == "factcheck":
        return _do_factcheck(prompt)
    if intent == "story":
        return _do_story(prompt)
    if intent == "preferences":
        return _do_preferences(prompt)
    return _do_chat(prompt)


def _do_newsletter(prompt: str, status=None) -> dict:
    prefs = st.session_state.preferences
    goal = _build_effective_goal(prompt, prefs)

    cache_key = response_cache.make_key(
        "newsletter", goal, tuple(prefs.get("topics", [])), prefs.get("tone", "")
    )
    cached = response_cache.get(cache_key)
    if cached:
        return {
            "role": "assistant",
            "content": "",
            "extra": {"type": "newsletter", "state": cached},
        }

    hitl = st.session_state.hitl_mode
    try:
        result = run_newsletter_agent(goal, human_in_the_loop=hitl)
        if hitl:
            return {
                "role": "assistant",
                "content": "",
                "extra": {
                    "type": "hitl_draft",
                    "state": result["state"],
                    "graph": result["graph"],
                    "config": result["config"],
                },
            }
        state = result["state"]
        if state.get("score", 0) >= MIN_QUALITY_SCORE:
            response_cache.set(cache_key, state)
        st.session_state.context_articles = (
            state.get("summaries", []) or state.get("articles", [])
        )
        return {
            "role": "assistant",
            "content": "",
            "extra": {"type": "newsletter", "state": state},
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"⚠️ {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


def _do_search_today(prompt: str) -> dict:
    try:
        prefs = st.session_state.preferences
        query, label = _extract_topic_query(prompt, prefs)
        articles = search_news(query, max_results=5)
        if not articles:
            return {
                "role": "assistant",
                "content": f"I couldn't find recent articles for **{label}**. Try a shorter query.",
                "extra": {"type": "text"},
            }
        st.session_state.context_articles = articles
        return {
            "role": "assistant",
            "content": f"**🔥 {label}**",
            "extra": {"type": "search", "articles": articles},
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"Search failed: {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


def _do_qa(prompt: str) -> dict:
    if not st.session_state.context_articles:
        return _do_chat(prompt)
    try:
        result = answer_question(prompt, st.session_state.context_articles)
        return {
            "role": "assistant",
            "content": result["answer"],
            "extra": {"type": "qa", "sources": result.get("sources", [])},
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"Q&A failed: {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


def _do_factcheck(prompt: str) -> dict:
    claim = prompt
    low = prompt.lower().strip()
    trivial = {
        "fact check", "fact-check", "verify this", "verify this.",
        "is this correct", "is this true", "check this",
    }
    if low in trivial and st.session_state.context_articles:
        claim = st.session_state.context_articles[0].get("title", "")
    if not claim:
        return {
            "role": "assistant",
            "content": "Give me a claim to fact-check.",
            "extra": {"type": "text"},
        }
    try:
        result = check_claim(claim)
        return {
            "role": "assistant",
            "content": result["reasoning"],
            "extra": {"type": "factcheck", **result, "claim": claim},
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"Fact-check failed: {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


def _do_story(prompt: str) -> dict:
    article = (
        st.session_state.context_articles[0]
        if st.session_state.context_articles
        else None
    )
    fallback = None if article else f"latest AI agent news {CURRENT_YEAR}"
    try:
        result = tell_story(article, fallback_query=fallback)
        return {
            "role": "assistant",
            "content": result["story"],
            "extra": {
                "type": "story",
                "title": result.get("title", ""),
                "facts": result.get("facts", []),
                "source_url": result.get("source_url", ""),
            },
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"Story failed: {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


def _do_preferences(prompt: str) -> dict:
    low = prompt.lower()
    updates: dict = {}
    try:
        prompt_tpl = (
            "Parse user preferences from this message.\n"
            'Return JSON: {"topics": [...], "tone": "...", "avoid": [...], '
            '"max_articles": <int>}\n'
            "Include only mentioned keys.\n\nMessage: {msg}"
        )
        text = _invoke_llm(
            0.0, prompt_tpl.format(msg=prompt), "prefs-parse", fast=True, max_tokens=120
        )
        data = extract_json(text)
        if isinstance(data, dict):
            updates = {k: v for k, v in data.items() if v}
    except Exception as e:
        print(f"[prefs] LLM parse failed: {e}", flush=True)

    if not updates.get("tone"):
        for t in ("professional", "casual", "technical", "concise"):
            if t in low:
                updates["tone"] = t
                break
    if not updates.get("avoid"):
        m = re.search(r"\bavoid\s+([\w\s,]+)", low)
        if m:
            avoid = [a.strip() for a in m.group(1).split(",") if a.strip()][:5]
            if avoid:
                updates["avoid"] = avoid
    if not updates.get("topics"):
        m = re.search(r"\b(?:prefer|like|want)\s+([\w\s,]+?)\s*(?:news|topics?)?$", low)
        if m:
            topics = [t.strip() for t in m.group(1).split(",") if t.strip()][:5]
            if topics:
                updates["topics"] = topics

    if not updates:
        return {
            "role": "assistant",
            "content": (
                'Try: "I prefer politics and weather news, avoid crypto, tone casual".'
            ),
            "extra": {"type": "text"},
        }

    updated = update_preferences(updates)
    st.session_state.preferences = updated
    return {
        "role": "assistant",
        "content": "✅ Preferences updated.",
        "extra": {"type": "text"},
    }


def _do_chat(prompt: str) -> dict:
    try:
        text = _invoke_llm(0.4, prompt, "chat", fast=True, max_tokens=220)
        return {"role": "assistant", "content": text.strip(), "extra": {"type": "text"}}
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"⚠️ {sanitize_error_for_ui(e)}",
            "extra": {"type": "text"},
        }


# ---------------------------------------------------------------
# Rendering — clean, no metrics/no paths/no HTML toggle
# ---------------------------------------------------------------
def _render_content(i: int, msg: dict, extra: dict):
    t = extra.get("type", "text")

    if t == "text":
        st.markdown(msg.get("content", ""))

    elif t == "search":
        if msg.get("content"):
            st.markdown(msg["content"])
        _render_article_cards(extra.get("articles") or [])

    elif t == "qa":
        st.markdown(msg.get("content", ""))
        sources = extra.get("sources") or []
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- [{s.get('title', '')}]({s.get('url', '')})")

    elif t == "newsletter":
        state = extra["state"]
        subject = state.get("subject", "Newsletter")
        body = state.get("draft_markdown", "")
        st.markdown(f"### 📧 {subject}")
        st.markdown(body)

    elif t == "hitl_draft":
        state = extra["state"]
        subject = state.get("subject", "Draft")
        body = state.get("draft_markdown", "")
        st.markdown(f"### 📧 {subject}")
        st.markdown(body)
        st.divider()
        approve_col, reject_col = st.columns(2)
        with approve_col:
            if st.button(
                "✅ Send",
                key=f"approve_{i}",
                type="primary",
                use_container_width=True,
                disabled=st.session_state.running,
            ):
                _hitl_approve(i)
        with reject_col:
            if st.button(
                "❌ Cancel",
                key=f"reject_{i}",
                use_container_width=True,
                disabled=st.session_state.running,
            ):
                _hitl_reject(i)

    elif t == "factcheck":
        verdict = extra.get("verdict", "UNVERIFIED")
        color = {
            "SUPPORTED": "green",
            "DISPUTED": "red",
            "UNVERIFIED": "orange",
            "OPINION": "gray",
        }.get(verdict, "gray")
        with st.container(border=True):
            if extra.get("claim"):
                st.caption(f"**Claim:** {extra['claim']}")
            st.markdown(f"### 🔎 Verdict: :{color}[{verdict}]")
            st.markdown(f"**Confidence:** {extra.get('confidence', 0)}%")
            st.markdown(msg.get("content", ""))
            evidence = extra.get("evidence") or []
            if evidence:
                st.markdown("**Evidence:**")
                for e in evidence:
                    st.markdown(f"- [{e.get('title', '')}]({e.get('url', '')})")
            st.caption(
                "⚠️ Automated cross-reference — always verify with primary sources."
            )

    elif t == "story":
        with st.container(border=True):
            if extra.get("title"):
                st.markdown(f"#### {extra['title']}")
            st.markdown(msg.get("content", ""))
            if extra.get("facts"):
                with st.expander("✅ Facts used"):
                    for f in extra["facts"]:
                        st.markdown(f"- {f}")
            if extra.get("source_url"):
                st.markdown(
                    f"**Source:** [{extra['source_url']}]({extra['source_url']})"
                )

    else:
        st.markdown(msg.get("content", ""))


def _hitl_approve(i: int):
    extra = st.session_state.messages[i].get("extra") or {}
    st.session_state.running = True
    try:
        final_state = resume_newsletter_agent_hitl(extra["graph"], extra["config"])
        st.session_state.messages[i] = {
            "role": "assistant",
            "content": "",
            "extra": {"type": "newsletter", "state": final_state},
        }
        st.session_state.context_articles = final_state.get(
            "summaries", []
        ) or final_state.get("articles", [])
    except Exception as e:
        st.error(f"Send failed: {sanitize_error_for_ui(e)}")
    finally:
        st.session_state.running = False
    st.rerun()


def _hitl_reject(i: int):
    st.session_state.messages[i] = {
        "role": "assistant",
        "content": "❌ Cancelled.",
        "extra": {"type": "text"},
    }
    st.rerun()


# ---------------------------------------------------------------
# Process pending prompt ONCE
# ---------------------------------------------------------------
if st.session_state.pending_prompt and not st.session_state.running:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    st.session_state.running = True

    st.session_state.messages.append(
        {"role": "user", "content": prompt, "extra": {"type": "text"}}
    )

    with st.chat_message("assistant"):
        with st.status("Working...", expanded=False) as status:
            try:
                reply = _process_prompt(prompt, status)
            except Exception as e:
                reply = {
                    "role": "assistant",
                    "content": f"⚠️ {sanitize_error_for_ui(e)}",
                    "extra": {"type": "text"},
                }
            status.update(label="Done", state="complete", expanded=False)

    st.session_state.messages.append(reply)
    st.session_state.running = False
    st.rerun()


# ---------------------------------------------------------------
# Quick actions
# ---------------------------------------------------------------
st.markdown("**Quick actions**")
q1, q2, q3, q4, q5 = st.columns(5)
disabled = st.session_state.running
if q1.button("📰 Weekly newsletter", use_container_width=True, disabled=disabled):
    _queue_prompt(
        "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
    )
    st.rerun()
if q2.button("🔥 Today's top news", use_container_width=True, disabled=disabled):
    _queue_prompt("Give me some recent news")
    st.rerun()
if q3.button("🔎 Fact-check", use_container_width=True, disabled=disabled):
    _queue_prompt("Fact-check this")
    st.rerun()
if q4.button("📖 Story mode", use_container_width=True, disabled=disabled):
    _queue_prompt("Tell the latest AI agent news as a story")
    st.rerun()
if q5.button("❓ Ask about news", use_container_width=True, disabled=disabled):
    _queue_prompt("Tell me more about the top article")
    st.rerun()

st.divider()

for _i, _msg in enumerate(st.session_state.messages):
    with st.chat_message(_msg["role"]):
        _render_content(_i, _msg, _msg.get("extra") or {})

if st.session_state.running:
    st.info("⏳ Working...")

if _prompt := st.chat_input(
    "Ask about news on any topic...", disabled=st.session_state.running
):
    _queue_prompt(_prompt)
    st.rerun()