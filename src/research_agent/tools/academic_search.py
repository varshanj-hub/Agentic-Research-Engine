"""
Academic search tools: arXiv + OpenAlex.

Both follow the same Callable[[str], list[dict]] shape as
tools/web_search_tool.py, so nodes/research_agent.py takes them as injected
dependencies rather than hardcoding a provider — swap either out (e.g. for
Crossref, PubMed, Europe PMC) without touching node code.

OpenAlex replaces Semantic Scholar: free, cross-disciplinary corpus far larger
than Semantic Scholar's, and (as of Feb 13, 2026) it REQUIRES a free API key —
the old mailto-based "polite pool" was retired. Get a key at
https://openalex.org/settings/api and set OPENALEX_API_KEY in your .env.
Docs: https://docs.openalex.org
"""

import time
import xml.etree.ElementTree as ET

import requests

from research_agent.config import ARXIV_BASE_URL, OPENALEX_API_KEY, OPENALEX_BASE_URL
from research_agent.utils.text import truncate


# --------------------------------------------------------------------------
# arXiv (free, no API key)
# --------------------------------------------------------------------------

def arxiv_search_tool(query: str, max_results: int = 3) -> list[dict]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(ARXIV_BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
    except requests.RequestException:
        return []
    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        published_el = entry.find("atom:published", ns)
        id_el = entry.find("atom:id", ns)
        if title_el is None or id_el is None:
            continue
        results.append({
            "title": (title_el.text or "").strip(),
            "summary": truncate((summary_el.text or "").strip()),
            "published": (published_el.text or "")[:10],
            "url": id_el.text,
            "source": "arxiv",
        })
    return results


def extract_arxiv_id(url: str) -> str:
    """Pull the bare arXiv id (e.g. '2401.12345') out of an arxiv.org URL."""
    if "/abs/" in url:
        return url.split("/abs/")[-1]
    return ""


# --------------------------------------------------------------------------
# OpenAlex (free API key required since Feb 13, 2026)
# --------------------------------------------------------------------------

def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex returns abstracts as an inverted index ({word: [positions]})
    instead of plain text (a licensing quirk of their data). Rebuild it."""
    if not inverted_index:
        return ""
    position_map: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            position_map[pos] = word
    if not position_map:
        return ""
    max_pos = max(position_map.keys())
    return " ".join(position_map.get(i, "") for i in range(max_pos + 1)).strip()


def _openalex_arxiv_id(work: dict) -> str:
    """OpenAlex records arXiv-hosted works under `locations`; pull the id out
    of the landing page URL if present, so we can dedupe against arXiv results."""
    for loc in work.get("locations", []) or []:
        landing = (loc.get("landing_page_url") or "")
        if "arxiv.org/abs/" in landing:
            return landing.split("/abs/")[-1]
    return ""


def openalex_search_tool(query: str, max_results: int = 3, retries: int = 2) -> list[dict]:
    if not OPENALEX_API_KEY:
        raise RuntimeError(
            "OPENALEX_API_KEY is not set. OpenAlex has required a free API key "
            "for all requests since Feb 13, 2026 — get one at "
            "https://openalex.org/settings/api and add it to your .env "
            "(see .env.example)."
        )

    params = {
        "search": query,
        "per_page": max_results,
        "sort": "relevance_score:desc",
        "api_key": OPENALEX_API_KEY,
    }

    for attempt in range(retries + 1):
        try:
            resp = requests.get(OPENALEX_BASE_URL, params=params, timeout=10)
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            data = resp.json().get("results", [])
            out = []
            for w in data:
                abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
                primary_location = w.get("primary_location") or {}
                url = (
                    primary_location.get("landing_page_url")
                    or w.get("doi")
                    or w.get("id", "")
                )
                out.append({
                    "title": w.get("title") or w.get("display_name") or "",
                    "summary": truncate(abstract),
                    "published": str(w.get("publication_year") or ""),
                    "url": url,
                    "citation_count": w.get("cited_by_count", 0),
                    "arxiv_id": _openalex_arxiv_id(w),
                    "source": "openalex",
                })
            return out
        except requests.RequestException:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            return []
    return []
