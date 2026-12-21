"""Reusable tools — search, HTML builder, JSON extraction helper."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import markdown as md

from config import MAX_SEARCH_RESULTS

_SEARCH_CACHE: dict[str, list[dict]] = {}


def _do_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    results: list[dict] = []

    try:
        with DDGS() as ddgs:
            for r in ddgs.news(query, max_results=max_results):
                results.append({
                    "title": r.get("title", "").strip(),
                    "url": r.get("url") or r.get("href", ""),
                    "snippet": (r.get("body") or "").strip(),
                    "source": r.get("source", ""),
                    "date": r.get("date", ""),
                })
    except Exception as e:
        print(f"[search_news] news failed for '{query}': {e}", flush=True)

    if not results:
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({
                        "title": r.get("title", "").strip(),
                        "url": r.get("href", ""),
                        "snippet": (r.get("body") or "").strip(),
                        "source": "",
                        "date": "",
                    })
        except Exception as e2:
            print(f"[search_news] text fallback failed for '{query}': {e2}", flush=True)

    return [r for r in results if r["url"] and r["snippet"]]


def search_news(query: str, max_results: int | None = None, timeout: int = 25) -> list[dict]:
    """Search with cache + hard timeout so the agent never hangs."""
    max_results = max_results or MAX_SEARCH_RESULTS
    cache_key = f"{query.strip().lower()}::{max_results}"
    if cache_key in _SEARCH_CACHE:
        print(f"[search_news] cache hit: '{query}'", flush=True)
        return _SEARCH_CACHE[cache_key]

    print(f"[search_news] searching: {query}", flush=True)
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_do_search, query, max_results)
        try:
            res = fut.result(timeout=timeout)
            print(f"[search_news] found {len(res)} results for '{query}'", flush=True)
        except FuturesTimeout:
            print(f"[search_news] timed out after {timeout}s for '{query}'", flush=True)
            res = []
        except Exception as e:
            print(f"[search_news] error: {e}", flush=True)
            res = []

    _SEARCH_CACHE[cache_key] = res
    time.sleep(0.8)
    return res


_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>{subject}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 680px; margin: 0 auto; padding: 28px; color: #1f2937;
         line-height: 1.65; background: #fafafa; }}
  h1 {{ color: #111827; border-bottom: 3px solid #4f46e5; padding-bottom: 10px; }}
  h2 {{ color: #4f46e5; margin-top: 30px; }}
  h3 {{ color: #374151; }}
  a {{ color: #4f46e5; text-decoration: none; font-weight: 500; }}
  a:hover {{ text-decoration: underline; }}
  ul {{ padding-left: 20px; }}
  li {{ margin: 6px 0; }}
  .footer {{ margin-top: 44px; padding-top: 18px; border-top: 1px solid #e5e7eb;
             color: #6b7280; font-size: 13px; }}
  blockquote {{ border-left: 3px solid #4f46e5; margin: 14px 0;
                padding: 6px 14px; color: #6b7280; }}
</style>
</head>
<body>
{body_html}
<div class="footer">
  <p>You're receiving this because you subscribed to our AI Agent Weekly newsletter.</p>
</div>
</body>
</html>"""


def build_html(subject: str, markdown_body: str) -> str:
    body_html = md.markdown(markdown_body, extensions=["extra", "nl2br"])
    return _HTML_TEMPLATE.format(subject=subject, body_html=body_html)


def extract_json(text: str) -> dict | list | None:
    """Best-effort JSON parser from a noisy LLM response."""
    if not text:
        return None

    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass

    return None