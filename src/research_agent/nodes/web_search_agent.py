"""Web search agent node: runs the injected search_tool over each planned
web_search sub-query and emits Evidence records."""

import time
from datetime import datetime, timezone
from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.state import Evidence, SupervisorState


def make_web_search_agent_node(search_tool: Callable[[str], list[dict]]):
    def web_search_node(state: SupervisorState, config: RunnableConfig) -> dict:
        plan = state.get("plan", [])
        run_id = state.get("run_id") or config.get("configurable", {}).get("run_id", "unknown")
        start_iso = datetime.now(timezone.utc).isoformat()

        web_steps = [
            s for s in plan
            if "web_search" in s.get("target_agents", []) or "both" in s.get("target_agents", [])
        ]
        if not web_steps:
            web_steps = [{"sub_query": state["user_query"], "step_id": "fallback"}]

        all_evidence: list[Evidence] = []
        errors: list[dict] = []

        for step in web_steps:
            q = step["sub_query"]
            t0_call = time.perf_counter()

            try:
                results = search_tool(q)
            except Exception as e:
                errors.append({
                    "source": "web_search",
                    "step_id": step["step_id"],
                    "error": f"{type(e).__name__}: {e}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                continue

            for r in results:
                call_latency = round((time.perf_counter() - t0_call) * 1000, 2)
                snippet = r.get("snippet", r.get("summary", ""))
                all_evidence.append({
                    "source": "web_search",
                    "content": f"[{step['step_id']}] {r.get('title', '')}\n\n{snippet}",
                    "citations": [r.get("url", "")],
                    "timestamp": r.get("date", datetime.now(timezone.utc).isoformat()),
                    "agent_metrics": {
                        "start_time": start_iso,
                        "end_time": datetime.now(timezone.utc).isoformat(),
                        "model": "web-search-api",
                        "query_word_count": len(q.split()),
                        "result_word_count": len(snippet.split()),
                        "total_word_count": len(q.split()) + len(snippet.split()),
                        "latency_ms": call_latency,
                        "cost_usd": 0.0,
                        "run_id": run_id,
                    },
                })

        return {
            "web_results": all_evidence,
            "errors": errors,
        }

    return web_search_node
