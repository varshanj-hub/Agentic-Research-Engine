"""
Public high-level API. This is the module external callers (CLI script,
FastAPI app, notebooks) should import from — it owns the query cache and
default LLM/tool wiring so callers don't have to assemble the graph by hand.
"""

import uuid
from typing import Callable

from langgraph.types import Command

from research_agent.cache import QueryCache
from research_agent.config import GRAPH_TIMEOUT_SEC, QUERY_CACHE_SIZE, RATE_LIMIT_MIN_INTERVAL_SEC
from research_agent.graph import build_graph
from research_agent.llm import gemini_call_fn, gemini_factcheck_fn, gemini_guard_fn
from research_agent.state import initial_state
from research_agent.tools import arxiv_search_tool, openalex_search_tool, tavily_web_search_tool
from research_agent.utils import invoke_with_timeout

_query_cache = QueryCache(max_size=QUERY_CACHE_SIZE)


def _flush_langfuse(meta: dict) -> None:
    langfuse = meta.get("langfuse") if meta else None
    if langfuse and hasattr(langfuse, "flush"):
        langfuse.flush()


def run_research_query(
    query: str,
    llm_call_fn: Callable[[str], str] = gemini_call_fn,
    web_search_tool: Callable[[str], list[dict]] = tavily_web_search_tool,
    arxiv_tool: Callable[[str], list[dict]] = arxiv_search_tool,
    openalex_tool: Callable[[str], list[dict]] = openalex_search_tool,
    llm_guard_fn: Callable[[str], str] | None = gemini_guard_fn,
    llm_factcheck_fn: Callable[[str, list[str]], str] | None = gemini_factcheck_fn,
    checkpointer=None,
    use_langfuse: bool = True,
    graph_timeout: int = GRAPH_TIMEOUT_SEC,
    hitl_callback: Callable[[dict], dict] | None = None,
    max_hitl_rounds: int = 5,
    rate_limit_min_interval: float = RATE_LIMIT_MIN_INTERVAL_SEC,
) -> dict:
    """
    High-level API: check cache, build graph, run query, cache result.

    Defaults wire up Gemini (planner/synthesizer/critic/guard/factcheck),
    arXiv + OpenAlex (academic search), and Tavily (web search). Pass your
    own callables to swap any of these out — nothing downstream of
    `build_graph()` cares which provider they came from.

    HITL RESUME: the graph pauses at the human-review step via LangGraph's
    interrupt(). If `hitl_callback` is provided, it's called with the
    interrupt payload — a dict with keys `query`, `draft`, `critic_score`,
    `critic_issues`, `critic_suggestions`, `iteration` — and must return a
    dict with keys `status` ("approved" / "rejected" / "needs_work"),
    `reviewer_id`, and `feedback`. The graph is resumed automatically with
    that decision, looping until it finishes or `max_hitl_rounds` is hit
    (rejected/needs_work sends the graph back through the pipeline for
    another attempt, so more than one round is normal).

    Without `hitl_callback` (the default), a single invoke happens and the
    returned result may contain a `"__interrupt__"` key if the graph is
    paused — the caller is then responsible for resuming it themselves.

    `rate_limit_min_interval` defaults to the free-tier-safe value in
    config.py (13s, for Google's 5 RPM floor on some models). Pass 0 for
    stub/offline runs that don't hit a real API, or a smaller value if your
    key has a higher-RPM/paid tier.
    """
    cached = _query_cache.get(query)
    if cached:
        return {"result": cached, "cached": True}

    graph, meta = build_graph(
        llm_call_fn=llm_call_fn,
        web_search_tool=web_search_tool,
        arxiv_tool=arxiv_tool,
        openalex_tool=openalex_tool,
        llm_guard_fn=llm_guard_fn,
        llm_factcheck_fn=llm_factcheck_fn,
        checkpointer=checkpointer,
        use_langfuse=use_langfuse,
        rate_limit_min_interval=rate_limit_min_interval,
    )

    run_id = f"req-{uuid.uuid4().hex[:12]}"
    config = {
        "configurable": {
            "thread_id": f"thread-{uuid.uuid4().hex[:8]}",
            "run_id": run_id,
            "session_id": "default-session",
        },
        "metadata": {
            "run_id": run_id,
            "session_id": "default-session",
            "user_query": query,
        },
        "tags": ["research-agent", run_id],
    }

    if meta["langfuse_handler"]:
        config["callbacks"] = [meta["langfuse_handler"]]

    state = initial_state(query)

    try:
        result = invoke_with_timeout(graph, state, config, timeout_seconds=graph_timeout)

        rounds = 0
        while "__interrupt__" in result and hitl_callback is not None and rounds < max_hitl_rounds:
            interrupt_obj = result["__interrupt__"][0]
            # LangGraph wraps the payload in an Interrupt object with a
            # `.value` attribute; fall back to the raw object just in case
            # a different LangGraph version returns the payload directly.
            interrupt_payload = getattr(interrupt_obj, "value", interrupt_obj)

            human_decision = hitl_callback(interrupt_payload)

            result = invoke_with_timeout(
                graph, Command(resume=human_decision), config, timeout_seconds=graph_timeout
            )
            rounds += 1

        if "__interrupt__" in result:
            _flush_langfuse(meta)
            # Either no hitl_callback was given, or we hit max_hitl_rounds
            # without resolution — surface the pending interrupt to the caller.
            return {
                "result": result,
                "cached": False,
                "run_id": run_id,
                "awaiting_hitl": True,
            }

        _query_cache.set(query, result)
        _flush_langfuse(meta)
        return {"result": result, "cached": False, "run_id": run_id}
    except Exception as e:
        _flush_langfuse(meta)
        return {"error": str(e), "run_id": run_id}
