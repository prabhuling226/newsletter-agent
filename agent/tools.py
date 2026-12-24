"""Reusable tools — sanitized search, HTML builder, JSON parser."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from urllib.parse import urlparse

import markdown as md

from config import MAX_SEARCH_RESULTS
from agent.security import safe_url, safe_query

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
                url = safe_url(r.get("url") or r.get("href") or "")
                if not url:
                    continue
                results.append({
                    "title": r.get("title", "").strip(),
                    "url": url,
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
                    url = safe_url(r.get("href") or r.get("url") or "")
                    if not url:
                        continue
                    results.append({
                        "title": r.get("title", "").strip(),
                        "url": url,
                        "snippet": (r.get("body") or "").strip(),
                        "source": "",
                        "date": "",
                    })
        except Exception as e2:
            print(f"[search_news] text fallback failed for '{query}': {e2}", flush=True)

    return [r for r in results if r["url"] and r["snippet"]]


def _shorten_query(query: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", query)
    if len(words) <= 2:
        return []
    variants = []
    if len(words) > 4:
        variants.append(" ".join(words[:4]) + " news")
    if len(words) > 3:
        variants.append(" ".join(words[:3]) + " news")
    if len(words) > 2:
        variants.append(" ".join(words[:2]) + " news")
    return variants


def search_news(query: str, max_results: int | None = None, timeout: int = 20) -> list[dict]:
    max_results = max_results or MAX_SEARCH_RESULTS
    query = safe_query(query)
    if not query:
        return []

    cache_key = f"{query.lower()}::{max_results}"
    if cache_key in _SEARCH_CACHE:
        print(f"[search_news] cache hit: '{query}'", flush=True)
        return _SEARCH_CACHE[cache_key]

    print(f"[search_news] searching: {query}", flush=True)
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_do_search, query, max_results)
        try:
            results = fut.result(timeout=timeout)
        except FuturesTimeout:
            print(f"[search_news] timed out after {timeout}s", flush=True)
        except Exception as e:
            print(f"[search_news] error: {e}", flush=True)

    if not results:
        for alt in _shorten_query(query):
            print(f"[search_news] retrying shorter query: '{alt}'", flush=True)
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_do_search, alt, max_results)
                try:
                    results = fut.result(timeout=timeout)
                except Exception:
                    results = []
            if results:
                break

    print(f"[search_news] found {len(results)} results for '{query}'", flush=True)
    _SEARCH_CACHE[cache_key] = results
    time.sleep(0.4)
    return results


_HTML_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>{subject}</title></head>
<body>{body_html}</body></html>"""


def build_html(subject: str, markdown_body: str) -> str:
    body_html = md.markdown(markdown_body, extensions=["extra", "nl2br"])
    return _HTML_TEMPLATE.format(subject=subject, body_html=body_html)


def extract_json(text: str) -> dict | list | None:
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


def url_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""