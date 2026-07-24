"""
Research agent node: runs the injected arxiv_tool + openalex_tool over each
planned research sub-query, dedupes overlapping arXiv papers, and emits
Evidence records.

The actual HTTP calls live in tools/academic_search.py — this node only
orchestrates (fan-out per sub-query, dedup, Evidence formatting), the same
separation used for web_search_agent.py + tools/web_search_tool.py. Swap
either tool for a different provider (Crossref, PubMed, etc.) without
touching this file, as long as it returns the same list[dict] shape.
"""

import time
from datetime import datetime, timezone
from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.state import Evidence, SupervisorState
from research_agent.tools.academic_search import extract_arxiv_id


def make_research_agent_node(
    arxiv_tool: Callable[[str], list[dict]],
    openalex_tool: Callable[[str], list[dict]],
):
    def research_agent_node(state: SupervisorState, config: RunnableConfig) -> dict:
        plan = state.get("plan", [])
        run_id = state.get("run_id") or config.get("configurable", {}).get("run_id", "unknown")
        start_iso = datetime.now(timezone.utc).isoformat()

        research_steps = [
            s for s in plan
            if "research" in s.get("target_agents", []) or "both" in s.get("target_agents", [])
        ]
        if not research_steps:
            research_steps = [{"sub_query": state["user_query"], "step_id": "fallback"}]

        all_evidence: list[Evidence] = []
        seen_ids: set[str] = set()
        errors: list[dict] = []

        for step in research_steps:
            q = step["sub_query"]
            t0_call = time.perf_counter()

            try:
                arxiv = arxiv_tool(q)
            except Exception as e:
                errors.append({
                    "source": "research:arxiv",
                    "step_id": step["step_id"],
                    "error": f"{type(e).__name__}: {e}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                arxiv = []

            try:
                openalex = openalex_tool(q)
            except Exception as e:
                errors.append({
                    "source": "research:openalex",
                    "step_id": step["step_id"],
                    "error": f"{type(e).__name__}: {e}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                openalex = []

            # Dedupe: if OpenAlex already surfaced a given arXiv paper, drop the
            # raw arXiv duplicate (OpenAlex entry carries richer metadata, e.g.
            # citation counts).
            openalex_arxiv_ids = {r["arxiv_id"] for r in openalex if r.get("arxiv_id")}
            arxiv_clean = [r for r in arxiv if extract_arxiv_id(r["url"]) not in openalex_arxiv_ids]

            for r in arxiv_clean + openalex:
                dedup_key = r["url"]
                if dedup_key in seen_ids:
                    continue
                seen_ids.add(dedup_key)

                call_latency = round((time.perf_counter() - t0_call) * 1000, 2)
                all_evidence.append({
                    "source": "research",
                    "content": f"[{step['step_id']}] {r['title']}\n\n{r['summary']}",
                    "citations": [r["url"]],
                    "timestamp": r.get("published", ""),
                    "agent_metrics": {
                        "start_time": start_iso,
                        "end_time": datetime.now(timezone.utc).isoformat(),
                        "model": "arxiv-api/openalex-api",
                        "query_word_count": len(q.split()),
                        "result_word_count": len(r["summary"].split()),
                        "total_word_count": len(q.split()) + len(r["summary"].split()),
                        "latency_ms": call_latency,
                        "cost_usd": 0.0,
                        "run_id": run_id,
                    },
                })

        return {"research_findings": all_evidence, "errors": errors}

    return research_agent_node
