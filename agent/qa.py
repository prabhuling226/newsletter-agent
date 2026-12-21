"""Answer questions about cached articles (any topic)."""
from agent.nodes import _invoke_llm
from agent.tools import extract_json

_QA_PROMPT = """You are a helpful news assistant. Answer the question using ONLY the articles below.
If the articles don't contain the answer, say so plainly — do not invent facts.
Cite the article index for each claim.

QUESTION: {question}

ARTICLES:
{articles}

Return JSON only:
{{"answer": "concise answer (2-4 sentences)", "sources": [<indices you used>]}}"""


def _format_articles(articles: list[dict]) -> str:
    lines = []
    for i, a in enumerate(articles[:8]):
        title = a.get("title", "")
        snippet = (a.get("summary") or a.get("snippet") or "")[:400]
        lines.append(f"[{i}] {title}\n{snippet}")
    return "\n\n".join(lines)


def answer_question(question: str, articles: list[dict]) -> dict:
    if not articles:
        return {
            "answer": "I don't have any articles loaded yet. Ask for news first.",
            "sources": [],
        }

    prompt = _QA_PROMPT.format(
        question=question[:500],
        articles=_format_articles(articles),
    )
    text = _invoke_llm(temperature=0.2, prompt=prompt, tag="qa", fast=True, max_tokens=240)
    data = extract_json(text)
    if not isinstance(data, dict):
        return {"answer": text.strip(), "sources": []}

    answer = str(data.get("answer") or text).strip()
    idxs = data.get("sources") or []
    used = []
    if isinstance(idxs, list):
        for idx in idxs:
            try:
                i = int(idx)
                if 0 <= i < len(articles):
                    a = articles[i]
                    used.append({
                        "title": a.get("title", ""),
                        "url": a.get("url", ""),
                    })
            except (ValueError, TypeError):
                pass
    return {"answer": answer, "sources": used}