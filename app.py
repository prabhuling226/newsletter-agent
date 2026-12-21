"""Streamlit UI for the Newsletter Agent."""
# --- Workaround for Windows Smart App Control blocking _uuid_utils.pyd ---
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

import streamlit as st
import streamlit.components.v1 as components

from agent.graph import (
    run_newsletter_agent,
    resume_newsletter_agent_hitl,
)

st.set_page_config(page_title="Newsletter Agent", page_icon="📰", layout="wide")

DEFAULT_GOAL = (
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
)

for key, default in {
    "run_started": False,
    "running": False,
    "autonomous_result": None,
    "hitl_graph": None,
    "hitl_config": None,
    "hitl_state": None,
    "final_result": None,
    "error_msg": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


with st.sidebar:
    st.header("⚙️ Settings")
    mode_label = st.radio(
        "Execution Mode",
        ["🤖 Fully Autonomous", "👤 Human-in-the-Loop"],
    )
    human_in_the_loop = mode_label.startswith("👤")

    st.divider()
    st.subheader("📋 Example Goal")
    st.info(DEFAULT_GOAL)

    if st.button("🔄 Reset Session", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


st.title("📰 AI Newsletter Agent")
st.caption(
    "An autonomous agent that plans → researches → summarizes → writes → "
    "critiques → sends your weekly AI agent newsletter."
)

with st.form("goal_form"):
    goal = st.text_area("🎯 Goal (plain English)", value=DEFAULT_GOAL, height=90)
    submitted = st.form_submit_button(
        "▶️ Run Agent",
        type="primary",
        disabled=st.session_state.running,
    )

NODE_LABELS = {
    "planner": "🧭 Planning",
    "researcher": "🔍 Researching",
    "summarizer": "📝 Summarizing",
    "writer": "✍️ Writing",
    "critic": "🔎 Critiquing",
    "html": "🎨 Rendering HTML",
    "sender": "📤 Sending",
}


def make_progress_cb(status_container):
    log_placeholder = status_container.empty()
    lines: list[str] = []

    def cb(node_name: str, update: dict):
        label = NODE_LABELS.get(node_name, node_name)
        detail = ""
        if node_name == "planner":
            detail = f" → {len(update.get('search_queries', []))} queries"
        elif node_name == "researcher":
            detail = f" → {len(update.get('articles', []))} articles found"
        elif node_name == "summarizer":
            detail = f" → {len(update.get('summaries', []))} summaries"
        elif node_name == "writer":
            detail = f" → draft v{update.get('revision_count', '?')}"
        elif node_name == "critic":
            detail = f" → score {update.get('score', '?')}/10"
        lines.append(f"✅ {label}{detail}")
        log_placeholder.markdown("\n\n".join(lines))

    return cb


def render_result(state: dict):
    st.success("✅ Newsletter generated!")

    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{state.get('score', '—')}/10")
    c2.metric("Articles", len(state.get("summaries", [])))
    c3.metric("Drafts", state.get("revision_count", 0))

    st.subheader("📧 Subject Line")
    st.code(state.get("subject", "—"), language=None)

    st.subheader("📄 Markdown Preview")
    with st.expander("Show Markdown", expanded=False):
        st.markdown(state.get("draft_markdown", "_empty_"))

    st.subheader("🌐 HTML Preview")
    html = state.get("draft_html", "")
    if html:
        st.html(html)
    else:
        st.info("No HTML draft available.")

    st.subheader("💾 Saved Output")
    st.code(state.get("final_output", "—"), language=None)

    if state.get("critique"):
        st.subheader("🔎 Critic's Feedback")
        st.info(state["critique"])


if submitted and not st.session_state.running:
    st.session_state.run_started = True
    st.session_state.running = True
    st.session_state.autonomous_result = None
    st.session_state.hitl_graph = None
    st.session_state.hitl_config = None
    st.session_state.hitl_state = None
    st.session_state.final_result = None
    st.session_state.error_msg = None
    st.rerun()


if st.session_state.run_started:
    st.divider()

    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)
        if st.button("🔁 Clear & Retry"):
            st.session_state.error_msg = None
            st.session_state.running = False
            st.session_state.run_started = False
            st.rerun()

    if not human_in_the_loop:
        if st.session_state.autonomous_result is None and not st.session_state.error_msg:
            with st.status("🤖 Running agent...", expanded=True) as status:
                try:
                    cb = make_progress_cb(status)
                    result = run_newsletter_agent(
                        goal, human_in_the_loop=False, progress_cb=cb
                    )
                    st.session_state.autonomous_result = result
                    status.update(label="✅ Agent finished", state="complete")
                except Exception as e:
                    st.session_state.error_msg = str(e)
                    status.update(label="❌ Failed", state="error")
                finally:
                    st.session_state.running = False
            st.rerun()

        if st.session_state.autonomous_result:
            render_result(st.session_state.autonomous_result["state"])

    else:
        if (
            st.session_state.hitl_graph is None
            and st.session_state.final_result is None
            and not st.session_state.error_msg
        ):
            with st.status("👤 Running agent (pauses before sending)...", expanded=True) as status:
                try:
                    cb = make_progress_cb(status)
                    result = run_newsletter_agent(
                        goal, human_in_the_loop=True, progress_cb=cb
                    )
                    st.session_state.hitl_graph = result["graph"]
                    st.session_state.hitl_config = result["config"]
                    st.session_state.hitl_state = result["state"]
                    status.update(
                        label="⏸️ Paused — awaiting your approval",
                        state="complete",
                    )
                except Exception as e:
                    st.session_state.error_msg = str(e)
                    status.update(label="❌ Failed", state="error")
                finally:
                    st.session_state.running = False

        if st.session_state.hitl_graph is not None:
            state = st.session_state.hitl_state
            st.info("⏸️ **Paused before sending.** Review the draft and approve or reject.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Score", f"{state.get('score', '—')}/10")
            c2.metric("Articles", len(state.get("summaries", [])))
            c3.metric("Drafts", state.get("revision_count", 0))

            st.subheader("📧 Subject Line")
            st.code(state.get("subject", "—"), language=None)

            st.subheader("📄 Markdown Preview")
            st.markdown(state.get("draft_markdown", "_empty_"))

            if state.get("critique"):
                st.subheader("🔎 Critic's Feedback")
                st.info(state["critique"])

            st.divider()
            approve_col, reject_col = st.columns(2)

            with approve_col:
                if st.button("✅ Approve & Send", type="primary", use_container_width=True):
                    with st.status("📤 Sending...", expanded=True) as status:
                        try:
                            final_state = resume_newsletter_agent_hitl(
                                st.session_state.hitl_graph,
                                st.session_state.hitl_config,
                            )
                            st.session_state.final_result = final_state
                            st.session_state.hitl_graph = None
                            status.update(label="✅ Sent", state="complete")
                        except Exception as e:
                            st.session_state.error_msg = str(e)
                            status.update(label="❌ Send failed", state="error")
                    st.rerun()

            with reject_col:
                if st.button("❌ Reject", use_container_width=True):
                    st.session_state.hitl_graph = None
                    st.session_state.run_started = False
                    st.session_state.running = False
                    st.rerun()

        if st.session_state.final_result:
            render_result(st.session_state.final_result)