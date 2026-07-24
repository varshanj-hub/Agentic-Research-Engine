"""Langfuse client/handler setup and small helpers for logging non-LLM node
spans and critic/HITL scores onto a trace."""

from datetime import datetime, timezone

from research_agent.config import LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
from research_agent.state import AgentMetrics, CriticReview, HITLReview

try:
    from langfuse import Langfuse
    try:
        from langfuse.callback import CallbackHandler
    except ImportError:
        from langfuse.langchain import CallbackHandler

    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


def init_langfuse() -> tuple | None:
    """Initialize Langfuse client + LangGraph callback handler.

    Returns None if the langfuse package isn't installed or credentials are
    missing — callers should treat that as "observability disabled" rather
    than an error.
    """
    if not LANGFUSE_AVAILABLE:
        return None
    if not LANGFUSE_PUBLIC_KEY or not LANGFUSE_SECRET_KEY:
        return None

    langfuse = Langfuse(
        public_key=LANGFUSE_PUBLIC_KEY,
        secret_key=LANGFUSE_SECRET_KEY,
        host=LANGFUSE_HOST,
    )
    try:
        handler = CallbackHandler(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    except TypeError:
        handler = CallbackHandler(public_key=LANGFUSE_PUBLIC_KEY)
    return langfuse, handler


def log_node_metrics(langfuse, run_id: str, node_name: str, metrics: AgentMetrics) -> None:
    """Emit a custom span for non-LLM agents (research, web_search)."""
    if langfuse is None:
        return
    langfuse.span(
        trace_id=run_id,
        name=node_name,
        start_time=metrics["start_time"],
        end_time=metrics.get("end_time", datetime.now(timezone.utc).isoformat()),
        metadata={
            "latency_ms": metrics.get("latency_ms"),
            "query_word_count": metrics.get("query_word_count"),
            "result_word_count": metrics.get("result_word_count"),
            "model": metrics.get("model"),
        },
    )


def log_critic_score(langfuse, trace_id: str, review: CriticReview) -> None:
    if langfuse is None:
        return
    langfuse.score(
        trace_id=trace_id,
        name="critic_score",
        value=review["score"],
        comment="; ".join(review["issues"]),
    )


def log_hitl_score(langfuse, trace_id: str, review: HITLReview) -> None:
    if langfuse is None:
        return
    status_map = {"approved": 1.0, "needs_work": 0.5, "rejected": 0.0, "pending": 0.0}
    langfuse.score(
        trace_id=trace_id,
        name="hitl_decision",
        value=status_map.get(review["status"], 0.0),
        comment=review.get("feedback", ""),
    )
