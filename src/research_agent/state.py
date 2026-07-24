"""
All shared state / schema definitions for the graph.

Kept dependency-free (stdlib only) so every other module can import from
here without risk of circular imports.
"""

import operator
from typing import Annotated, Literal, TypedDict


class AgentMetrics(TypedDict, total=False):
    start_time: str
    end_time: str
    query_word_count: int
    result_word_count: int
    total_word_count: int
    latency_ms: float
    model: str
    cost_usd: float
    run_id: str


class Evidence(TypedDict):
    source: Literal["planner", "research", "web_search"]
    content: str
    citations: list[str]
    timestamp: str
    agent_metrics: AgentMetrics


class ConflictRecord(TypedDict):
    claim_a: str
    claim_b: str
    source_a: Literal["planner", "research", "web_search"]
    source_b: Literal["planner", "research", "web_search"]
    conflict_type: Literal[
        "factual_contradiction", "outdated_vs_current",
        "partial_overlap", "unverifiable"
    ]
    resolution: str | None
    resolved_by: Literal["synthesizer", "critic", "hitl"] | None


class CriticReview(TypedDict):
    approved: bool
    score: float
    issues: list[str]
    issue_tags: list[Literal[
        "missing_evidence", "incomplete", "contradiction",
        "outdated", "sloppy_synthesis", "tone", "safety", "citations"
    ]]
    suggestions: list[str]
    reviewed_at: str


class HITLReview(TypedDict):
    status: Literal["pending", "approved", "rejected", "needs_work"]
    reviewer_id: str | None
    feedback: str | None
    reviewed_at: str | None


class GuardrailAction(TypedDict):
    type: Literal["pass", "block", "redact"]
    reason: str
    severity: Literal["none", "low", "medium", "high", "critical"]
    redacted_spans: list[dict] | None
    replacement_text: str | None


class GuardrailResult(TypedDict):
    passed: bool
    action: GuardrailAction
    triggered_rules: list[str]
    confidence: float


class TraceMetadata(TypedDict):
    trace_id: str
    span_id: str
    parent_span_id: str | None
    session_id: str


class SupervisorState(TypedDict):
    user_query: str
    query_metadata: dict
    input_guardrail: GuardrailResult
    plan: list[dict]
    research_findings: list[Evidence]
    web_results: list[Evidence]
    conflicts: list[ConflictRecord]
    collected_evidence: list[Evidence]
    draft_response: str | None
    critic_reviews: Annotated[list[CriticReview], operator.add]
    hitl_reviews: Annotated[list[HITLReview], operator.add]
    final_response: str | None
    formatted_citations: list[str]
    output_guardrail: GuardrailResult
    metrics: Annotated[list[AgentMetrics], operator.add]
    errors: Annotated[list[dict], operator.add]
    trace: TraceMetadata
    iteration_count: int
    supervisor_decision: Literal["full_research", "web_search_only", "resynthesize_only"] | None
    run_id: str | None
    next_node: str


def empty_guardrail_result() -> GuardrailResult:
    """Default 'pass' guardrail result, used to seed initial state."""
    return {
        "passed": True,
        "action": {
            "type": "pass",
            "reason": "",
            "severity": "none",
            "redacted_spans": None,
            "replacement_text": None,
        },
        "triggered_rules": [],
        "confidence": 0.0,
    }


def initial_state(query: str) -> SupervisorState:
    """Build a fresh SupervisorState for a new query."""
    from datetime import datetime, timezone

    return {
        "user_query": query,
        "query_metadata": {"timestamp": datetime.now(timezone.utc).isoformat()},
        "input_guardrail": empty_guardrail_result(),
        "plan": [],
        "research_findings": [],
        "web_results": [],
        "conflicts": [],
        "collected_evidence": [],
        "draft_response": None,
        "critic_reviews": [],
        "hitl_reviews": [],
        "final_response": None,
        "formatted_citations": [],
        "output_guardrail": empty_guardrail_result(),
        "metrics": [],
        "errors": [],
        "trace": {"trace_id": "", "span_id": "", "parent_span_id": None, "session_id": ""},
        "iteration_count": 0,
        "supervisor_decision": None,
        "run_id": None,
        "next_node": "input_guardrails",
    }
