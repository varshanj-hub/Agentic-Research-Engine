"""Supervisor node: sets up trace metadata / iteration counting, and routes
based on the latest critic review (full research vs targeted re-run vs resynthesize)."""

from langchain_core.runnables import RunnableConfig

from research_agent.state import SupervisorState, TraceMetadata


def make_supervisor_node():
    def supervisor_node(state: SupervisorState, config: RunnableConfig) -> dict:
        run_id = config.get("configurable", {}).get("run_id")
        if not run_id:
            run_id = str(config.get("run_id", "unknown"))
        session_id = config.get("configurable", {}).get("session_id", "default")

        trace: TraceMetadata = {
            "trace_id": run_id,
            "span_id": f"{run_id}-supervisor",
            "parent_span_id": None,
            "session_id": session_id,
        }

        return {
            "run_id": run_id,
            "trace": trace,
            "iteration_count": state.get("iteration_count", 0) + 1,
        }

    return supervisor_node


def supervisor_router(state: SupervisorState) -> str:
    critic_reviews = state.get("critic_reviews", [])
    if not critic_reviews:
        return "full_research"

    latest = critic_reviews[-1]
    tags = [t.lower() for t in latest.get("issue_tags", [])]
    has_evidence = bool(state.get("collected_evidence"))

    if "missing_evidence" in tags or "incomplete" in tags:
        return "full_research"
    elif any(t in tags for t in ["contradiction", "outdated"]):
        return "web_search_only"
    elif has_evidence and not any(
        t in tags for t in ["missing_evidence", "incomplete", "contradiction", "outdated"]
    ):
        return "resynthesize_only"
    else:
        return "full_research"
