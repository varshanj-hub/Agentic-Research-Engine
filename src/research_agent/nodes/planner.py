"""Planner node: decomposes the user query into sub-queries routed to research
(arXiv + OpenAlex) and/or web_search, via an LLM call (Gemini by default)."""

from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.config import MAX_PLAN_STEPS
from research_agent.state import SupervisorState
from research_agent.utils.text import extract_json

PLANNER_PROMPT = """You are a research planner. Break the user's query into focused sub-queries.

User Query: {query}

Available agents:
- research: arXiv + OpenAlex (academic, slower, no real-time)
- web_search: live web search (current events, fast, noisy)

Instructions:
1. Decompose into 1-4 concrete sub-queries
2. Assign each to "research", "web_search", or "both"
3. If the query needs real-time data, bias toward web_search
4. If the query needs rigorous facts, bias toward research
5. If uncertain, assign "both"

Respond with ONLY this JSON:
{{
  "plan": [
    {{
      "step_id": "1",
      "sub_query": "specific searchable question",
      "rationale": "why this sub-query helps",
      "target_agents": ["research", "web_search"]
    }}
  ]
}}
"""

DEFAULT_PLAN = [{
    "step_id": "fallback",
    "sub_query": "{query}",
    "rationale": "Planner failed; falling back to direct query",
    "target_agents": ["both"],
}]


def _inject_query(plan: list[dict], query: str) -> list[dict]:
    return [{**p, "sub_query": p["sub_query"].format(query=query)} for p in plan]


def _validate_plan(parsed: dict | None, query: str) -> dict:
    if parsed is None:
        return {"plan": _inject_query(DEFAULT_PLAN, query), "warning": "json_parse_failed"}
    if "plan" not in parsed or not isinstance(parsed["plan"], list):
        return {"plan": _inject_query(DEFAULT_PLAN, query), "warning": "missing_plan_key"}

    valid_agents = {"research", "web_search", "both"}
    validated = []
    seen_queries = set()

    for step in parsed["plan"][:MAX_PLAN_STEPS]:
        if not isinstance(step, dict):
            continue
        sq = step.get("sub_query", "").strip()
        if not sq or sq in seen_queries:
            continue
        targets = step.get("target_agents", [])
        if not isinstance(targets, list):
            targets = ["both"]
        targets = [t for t in targets if t in valid_agents] or ["both"]
        validated.append({
            "step_id": str(len(validated) + 1),
            "sub_query": sq,
            "rationale": str(step.get("rationale", ""))[:200],
            "target_agents": targets,
        })
        seen_queries.add(sq)

    if not validated:
        return {"plan": _inject_query(DEFAULT_PLAN, query), "warning": "no_valid_steps"}

    # Detect no-decomposition: if only 1 step and it's identical to original query, flag it
    if len(validated) == 1:
        only_sq = validated[0]["sub_query"].strip().lower()
        original = query.strip().lower()
        if only_sq == original or only_sq in original or original in only_sq:
            validated[0]["target_agents"] = ["both"]  # ensure both agents run
            return {"plan": validated, "warning": "planner_no_decomposition"}

    return {"plan": validated}


def make_planner_node(llm_call_fn: Callable[[str], str]):
    def planner_node(state: SupervisorState, config: RunnableConfig) -> dict:
        query = state["user_query"]
        prompt = PLANNER_PROMPT.format(query=query)
        try:
            raw = llm_call_fn(prompt)
            parsed = extract_json(raw)
            result = _validate_plan(parsed, query)
        except Exception:
            result = {"plan": _inject_query(DEFAULT_PLAN, query), "warning": "exception_in_planner"}
        return {"plan": result["plan"]}

    return planner_node
