"""Turn an article into a narrative with a facts appendix."""
from agent.nodes import _invoke_llm
from agent.tools import extract_json, search_news

_STORY_PROMPT = """Rewrite the article below as a 3-5 paragraph story for a weekly newsletter.
Every factual claim must come from the source. Do NOT add outside facts.

SOURCE TITLE: {title}
SOURCE SNIPPET: {snippet}

Return JSON only:
{{
  "title": "short story headline",
  "story": "3-5 paragraph narrative in Markdown",
  "facts": ["fact 1", "fact 2", "fact 3"]
}}"""


def tell_story(article: dict | None, fallback_query: str | None = None) -> dict:
    """Return {title, story, facts, source_url}."""
    if article is None and fallback_query:
        results = search_news(fallback_query, max_results=3)
        if results:
            article = {
                "title": results[0].get("title", ""),
                "snippet": results[0].get("snippet", ""),
                "url": results[0].get("url", ""),
            }

    if not article:
        return {
            "title": "No article found",
            "story": "I couldn't find a relevant article. Try naming a topic.",
            "facts": [],
            "source_url": "",
        }

    title = article.get("title", "Untitled")
    snippet = article.get("snippet") or article.get("summary") or ""
    source_url = article.get("url", "")

    if not snippet.strip():
        return {
            "title": title,
            "story": f"# {title}\n\n_No content available to narrate._",
            "facts": [],
            "source_url": source_url,
        }

    prompt = _STORY_PROMPT.format(title=title, snippet=snippet[:700])
    text = _invoke_llm(0.4, prompt, "story", fast=False, max_tokens=420)
    data = extract_json(text)
    if not isinstance(data, dict):
        return {
            "title": title,
            "story": text.strip(),
            "facts": [],
            "source_url": source_url,
        }

    facts_raw = data.get("facts") or []
    facts = [str(f).strip() for f in facts_raw if str(f).strip()][:6]

    return {
        "title": str(data.get("title") or title).strip(),
        "story": str(data.get("story") or text).strip(),
        "facts": facts,
        "source_url": source_url,
    }