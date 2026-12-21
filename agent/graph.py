"""LangGraph wiring + single-call entry point with global run lock."""
from uuid import uuid4
from typing import Callable

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from config import AGENT_RUN_LOCK, MIN_QUALITY_SCORE, MAX_REVISIONS
from agent.state import AgentState
from agent.nodes import (
    planner_node,
    researcher_node,
    summarizer_node,
    writer_node,
    critic_node,
    html_node,
    sender_node,
    reset_gemini_circuit,
)


def should_revise(state: dict) -> str:
    score = state.get("score", 0)
    rev_count = state.get("revision_count", 0)
    if score >= MIN_QUALITY_SCORE:
        return "pass"
    if rev_count > MAX_REVISIONS:
        return "pass"
    return "revise"


def build_graph(human_in_the_loop: bool = False):
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("writer", writer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("html", html_node)
    builder.add_node("sender", sender_node)

    builder.set_entry_point("planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "summarizer")
    builder.add_edge("summarizer", "writer")
    builder.add_edge("writer", "critic")
    builder.add_conditional_edges(
        "critic",
        should_revise,
        {"revise": "writer", "pass": "html"},
    )
    builder.add_edge("html", "sender")
    builder.add_edge("sender", END)

    memory = MemorySaver()
    compile_kwargs = {"checkpointer": memory}
    if human_in_the_loop:
        compile_kwargs["interrupt_before"] = ["sender"]
    return builder.compile(**compile_kwargs)


def _initial_state(goal: str) -> dict:
    return {
        "goal": goal,
        "plan": [],
        "search_queries": [],
        "articles": [],
        "summaries": [],
        "subject": "",
        "draft_markdown": "",
        "draft_html": "",
        "critique": "",
        "score": 0,
        "revision_count": 0,
        "final_output": "",
        "approved": False,
    }


def run_newsletter_agent(
    goal: str,
    human_in_the_loop: bool = False,
    progress_cb: Callable[[str, dict], None] | None = None,
) -> dict:
    """Single entry point required by the assignment. Serialized by AGENT_RUN_LOCK."""
    if not AGENT_RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("A newsletter agent run is already in progress. Please wait for it to finish.")

    try:
        reset_gemini_circuit()
        graph = build_graph(human_in_the_loop=human_in_the_loop)
        config = {"configurable": {"thread_id": f"newsletter-{uuid4().hex[:8]}"}}

        if progress_cb:
            for chunk in graph.stream(_initial_state(goal), config, stream_mode="updates"):
                node_name = next(iter(chunk.keys()))
                progress_cb(node_name, chunk[node_name])
        else:
            graph.invoke(_initial_state(goal), config)

        snapshot = graph.get_state(config)
        return {
            "state": snapshot.values,
            "graph": graph if human_in_the_loop else None,
            "config": config if human_in_the_loop else None,
        }
    finally:
        AGENT_RUN_LOCK.release()


def resume_newsletter_agent_hitl(
    graph,
    config: dict,
    progress_cb: Callable[[str, dict], None] | None = None,
) -> dict:
    if not AGENT_RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("Another agent run is in progress.")

    try:
        if progress_cb:
            for chunk in graph.stream(None, config, stream_mode="updates"):
                node_name = next(iter(chunk.keys()))
                progress_cb(node_name, chunk[node_name])
        else:
            graph.invoke(None, config)
        snapshot = graph.get_state(config)
        return snapshot.values
    finally:
        AGENT_RUN_LOCK.release()