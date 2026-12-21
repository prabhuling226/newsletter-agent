"""Agent state schema — the contract between all nodes."""
from typing import TypedDict


class AgentState(TypedDict, total=False):
    goal: str
    plan: list[str]
    search_queries: list[str]
    articles: list[dict]
    summaries: list[dict]
    subject: str
    draft_markdown: str
    draft_html: str
    critique: str
    score: int
    revision_count: int
    final_output: str
    approved: bool