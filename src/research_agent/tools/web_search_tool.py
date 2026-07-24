"""
Example live web-search tool implementation (Tavily).

The graph only requires: Callable[[str], list[dict]] where each dict has
at least {"title", "url"} and ideally {"snippet", "date"}.

Swap this for Serper/Bing/SerpAPI/etc — just keep the same return shape.
"""

import requests

from research_agent.config import WEB_SEARCH_API_KEY

TAVILY_URL = "https://api.tavily.com/search"


def tavily_web_search_tool(query: str, max_results: int = 5) -> list[dict]:
    if not WEB_SEARCH_API_KEY:
        raise RuntimeError(
            "WEB_SEARCH_API_KEY is not set. Add it to your .env (see .env.example)."
        )

    resp = requests.post(
        TAVILY_URL,
        json={
            "api_key": WEB_SEARCH_API_KEY,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()

    results = []
    for r in data.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "snippet": r.get("content", ""),
            "url": r.get("url", ""),
            "date": r.get("published_date", ""),
        })
    return results
