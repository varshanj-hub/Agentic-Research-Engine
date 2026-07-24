"""Human-in-the-loop node: pauses graph execution via LangGraph's interrupt()
so a human reviewer can approve/reject/request-rework on the draft."""

from datetime import datetime, timezone

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from research_agent.state import HITLReview, SupervisorState


def hitl_node(state: SupervisorState, config: RunnableConfig) -> dict:
    """
    Pauses graph execution via interrupt(). State is persisted to checkpointer.
    Process can exit safely; resume later with Command(resume={...}).
    This does NOT hang a thread — it serializes state and raises GraphInterrupt.
    """
    latest_critic = state["critic_reviews"][-1] if state["critic_reviews"] else None

    human_input = interrupt({
        "type": "hitl_review",
        "query": state["user_query"],
        "draft": state["draft_response"],
        "critic_score": latest_critic["score"] if latest_critic else None,
        "critic_issues": latest_critic["issues"] if latest_critic else [],
        "critic_suggestions": latest_critic["suggestions"] if latest_critic else [],
        "iteration": state.get("iteration_count", 0),
    })

    review: HITLReview = {
        "status": human_input.get("status", "needs_work"),
        "reviewer_id": human_input.get("reviewer_id"),
        "feedback": human_input.get("feedback"),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }

    return {"hitl_reviews": [review]}


def hitl_router(state: SupervisorState) -> str:
    reviews = state.get("hitl_reviews", [])
    if not reviews:
        return "supervisor"

    latest = reviews[-1]
    if latest["status"] == "approved":
        return "citation_formatter"
    else:
        return "supervisor"
