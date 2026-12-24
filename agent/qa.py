"""Answer questions about cached articles."""
from agent.nodes import _invoke_llm
from agent.tools import extract_json

_QA_PROMPT = """Answer the question using ONLY the articles below.
If the articles don't contain the answer, say so plainly. Cite indices.

QUESTION: {question}

ARTICLES:
{articles}

Return JSON only:
{{"answer": "concise answer (2-4 sentences)", "sources": [<indices>]}}"""


def _format_articles(articles: list[dict]) -> str:
    lines = []
    for i, a in enumerate(articles[:8]):
        title = a.get("title", "")
        snippet = (a.get("summary") or a.get("snippet") or "")[:400]
        lines.append(f"[{i}] {title}\n{snippet}")
    return "\n\n".join(lines)


def answer_question(question: str, articles: list[dict]) -> dict:
    if not articles:
        return {"answer": "No articles loaded yet. Ask for news first.", "sources": []}
    prompt = _QA_PROMPT.format(question=question[:500], articles=_format_articles(articles))
    text = _invoke_llm(temperature=0.2, prompt=prompt, tag="qa", fast=True, max_tokens=240)
    data = extract_json(text)
    if not isinstance(data, dict):
        return {"answer": text.strip(), "sources": []}
    answer = str(data.get("answer") or text).strip()
    used = []
    for idx in data.get("sources") or []:
        try:
            i = int(idx)
            if 0 <= i < len(articles):
                used.append({"title": articles[i].get("title", ""), "url": articles[i].get("url", "")})
        except (ValueError, TypeError):
            pass
    return {"answer": answer, "sources": used}