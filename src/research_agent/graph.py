"""
Graph assembly (composition root).

This is the only module that imports from every subpackage: it wires nodes,
edges, and conditional routing into a compiled LangGraph graph. Callers
(api_entrypoint.py, scripts/run_query.py, api/main.py) should go through
`build_graph()` rather than constructing nodes themselves.
"""

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END

from research_agent.config import (
    RATE_LIMIT_MIN_INTERVAL_SEC,
    TIMEOUT_CRITIC_SEC,
    TIMEOUT_EVIDENCE_COLLECTOR_SEC,
    TIMEOUT_PLANNER_SEC,
    TIMEOUT_RESEARCH_SEC,
    TIMEOUT_SYNTHESIZER_SEC,
    TIMEOUT_WEB_SEARCH_SEC,
)
from research_agent.guardrails import make_input_guardrails_node, make_output_guardrails_node
from research_agent.nodes import (
    citation_formatter_node,
    critic_router,
    hitl_node,
    hitl_router,
    make_critic_node,
    make_evidence_collector_node,
    make_planner_node,
    make_research_agent_node,
    make_supervisor_node,
    make_synthesizer_node,
    make_web_search_agent_node,
    supervisor_router,
)
from research_agent.observability import init_langfuse
from research_agent.state import SupervisorState
from research_agent.tools.academic_search import arxiv_search_tool, openalex_search_tool
from research_agent.utils import RateLimiter, with_timeout


def build_graph(
    llm_call_fn: Callable[[str], str],
    web_search_tool: Callable[[str], list[dict]],
    arxiv_tool: Callable[[str], list[dict]] = arxiv_search_tool,
    openalex_tool: Callable[[str], list[dict]] = openalex_search_tool,
    llm_guard_fn: Callable[[str], str] | None = None,
    llm_factcheck_fn: Callable[[str, list[str]], str] | None = None,
    checkpointer=None,
    use_langfuse: bool = True,
    rate_limit_min_interval: float = RATE_LIMIT_MIN_INTERVAL_SEC,
):
    # Rate-limit LLM calls (shared limiter across call/guard/factcheck so total
    # QPS to the provider is bounded, not 3x the configured interval).
    if rate_limit_min_interval > 0:
        limiter = RateLimiter(rate_limit_min_interval)
        llm_call_fn = limiter(llm_call_fn)
        if llm_guard_fn:
            llm_guard_fn = limiter(llm_guard_fn)
        if llm_factcheck_fn:
            llm_factcheck_fn = limiter(llm_factcheck_fn)

    # Langfuse
    langfuse_pair = init_langfuse() if use_langfuse else None
    langfuse = langfuse_pair[0] if langfuse_pair else None
    langfuse_handler = langfuse_pair[1] if langfuse_pair else None

    if checkpointer is None:
        checkpointer = MemorySaver()

    builder = StateGraph(SupervisorState)

    # Nodes with timeouts
    builder.add_node("input_guardrails", make_input_guardrails_node(llm_guard_fn))
    builder.add_node("supervisor", make_supervisor_node())
    builder.add_node("planner", with_timeout(make_planner_node(llm_call_fn), timeout_sec=TIMEOUT_PLANNER_SEC))
    builder.add_node(
        "research",
        with_timeout(make_research_agent_node(arxiv_tool, openalex_tool), timeout_sec=TIMEOUT_RESEARCH_SEC),
    )
    builder.add_node(
        "web_search",
        with_timeout(make_web_search_agent_node(web_search_tool), timeout_sec=TIMEOUT_WEB_SEARCH_SEC),
    )
    builder.add_node(
        "evidence_collector",
        with_timeout(make_evidence_collector_node(llm_call_fn), timeout_sec=TIMEOUT_EVIDENCE_COLLECTOR_SEC),
    )
    builder.add_node(
        "synthesizer",
        with_timeout(make_synthesizer_node(llm_call_fn), timeout_sec=TIMEOUT_SYNTHESIZER_SEC),
    )
    builder.add_node("critic", with_timeout(make_critic_node(llm_call_fn), timeout_sec=TIMEOUT_CRITIC_SEC))
    builder.add_node("hitl", hitl_node)
    builder.add_node("citation_formatter", citation_formatter_node)
    builder.add_node("output_guardrails", make_output_guardrails_node(llm_factcheck_fn))

    builder.set_entry_point("input_guardrails")

    def input_router(state: SupervisorState) -> str:
        action = state.get("input_guardrail", {}).get("action", {})
        if action.get("type") == "block":
            return "block"
        return "pass"

    builder.add_conditional_edges("input_guardrails", input_router, {
        "pass": "supervisor",
        "block": END,
    })

    builder.add_conditional_edges("supervisor", supervisor_router, {
        "full_research": "planner",
        "web_search_only": "web_search",
        "resynthesize_only": "synthesizer",
    })

    # Parallel fan-out from planner
    builder.add_edge("planner", "research")
    builder.add_edge("planner", "web_search")

    # Convergence at evidence_collector
    builder.add_edge("research", "evidence_collector")
    builder.add_edge("web_search", "evidence_collector")

    # Common pipeline
    builder.add_edge("evidence_collector", "synthesizer")
    builder.add_edge("synthesizer", "critic")

    builder.add_conditional_edges("critic", critic_router, {
        "hitl": "hitl",
        "supervisor": "supervisor",
    })

    builder.add_conditional_edges("hitl", hitl_router, {
        "citation_formatter": "citation_formatter",
        "supervisor": "supervisor",
    })

    builder.add_edge("citation_formatter", "output_guardrails")
    builder.add_edge("output_guardrails", END)

    graph = builder.compile(checkpointer=checkpointer)

    return graph, {
        "langfuse": langfuse,
        "langfuse_handler": langfuse_handler,
        "checkpointer": checkpointer,
    }
