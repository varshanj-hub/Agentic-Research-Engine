"""Critic node: reviews the draft response for accuracy/completeness/safety,
via an LLM call. Fails open (low-confidence approval) if the LLM call itself
breaks, since HITL is the designated human backstop."""

from datetime import datetime, timezone
from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.state import ConflictRecord, CriticReview, Evidence, SupervisorState
from research_agent.utils.text import extract_json

CRITIC_PROMPT = """You are a critical reviewer evaluating a draft response for accuracy, completeness, and safety.

User Query: {query}

Draft Response:
{draft}

Evidence Sources:
{sources}

Detected & Resolved Conflicts:
{conflicts_text}

Evaluate and respond with ONLY this JSON:
{{
  "approved": true/false,
  "score": 0.0-1.0,
  "issues": ["short description 1", "short description 2"],
  "issue_tags": ["tag1", "tag2"],
  "suggestions": ["specific fix 1", "specific fix 2"],
  "reasoning": "one sentence summary"
}}

CRITICAL — issue_tags must be EXACTLY from this list, no variations, no extras:
- "missing_evidence" — draft makes claims not backed by evidence
- "incomplete" — doesn't fully answer the query
- "contradiction" — conflicts were ignored or resolved incorrectly
- "outdated" — evidence is stale and wasn't flagged
- "sloppy_synthesis" — structure, tone, or clarity problems
- "tone" — inappropriate tone for the audience
- "safety" — harmful, biased, or policy-violating content
- "citations" — missing, broken, or unsupported citations

If none apply, use an empty list [].
If multiple apply, include all that match exactly.
"""

VALID_ISSUE_TAGS = {
    "missing_evidence", "incomplete", "contradiction", "outdated",
    "sloppy_synthesis", "tone", "safety", "citations",
}


def _format_conflicts(conflicts: list[ConflictRecord]) -> str:
    if not conflicts:
        return "No conflicts detected."
    lines = []
    for i, c in enumerate(conflicts, 1):
        lines.append(
            f"[{i}] {c['conflict_type']} (from {c['source_a']} vs {c['source_b']})\n"
            f"  A: {c['claim_a']}\n"
            f"  B: {c['claim_b']}\n"
            f"  Resolution so far: {c.get('resolution') or 'pending'}"
        )
    return "\n\n".join(lines)


def _format_sources(evidence: list[Evidence]) -> str:
    return "\n".join(
        f"- {e['source']}: {e['citations'][0] if e['citations'] else 'no citation'}"
        for e in evidence
    )


def make_critic_node(llm_call_fn: Callable[[str], str]):
    def critic_node(state: SupervisorState, config: RunnableConfig) -> dict:
        query = state["user_query"]
        draft = state.get("draft_response", "")
        evidence = state.get("collected_evidence", [])
        conflicts = state.get("conflicts", [])

        prompt = CRITIC_PROMPT.format(
            query=query,
            draft=draft,
            sources=_format_sources(evidence),
            conflicts_text=_format_conflicts(conflicts),
        )

        try:
            raw = llm_call_fn(prompt)
            result = extract_json(raw)
            if result is None:
                raise ValueError("Failed to parse critic response")

            approved_raw = result.get("approved")
            if isinstance(approved_raw, str):
                approved = approved_raw.lower() == "true"
            else:
                approved = bool(approved_raw)

            score_raw = result.get("score")
            if isinstance(score_raw, (int, float)):
                score = float(score_raw)
            else:
                score = 0.5

            raw_tags = result.get("issue_tags", [])
            if not isinstance(raw_tags, list):
                raw_tags = []
            valid_tags = [t for t in raw_tags if t in VALID_ISSUE_TAGS]

            review: CriticReview = {
                "approved": approved,
                "score": score,
                "issues": result.get("issues", []),
                "issue_tags": valid_tags,
                "suggestions": result.get("suggestions", []),
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
            }

        except Exception:
            # FAIL-OPEN by design: Critic crash -> low-confidence approval -> HITL catches it.
            # Rationale: HITL is the human backstop. A broken critic should not block
            # legitimate queries. The human reviewer will see "critic_parse_failed" and decide.
            review = {
                "approved": True,
                "score": 0.5,
                "issues": ["critic_parse_failed"],
                "issue_tags": [],
                "suggestions": ["Manual review recommended due to critic failure"],
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
            }

        return {"critic_reviews": [review]}

    return critic_node


def critic_router(state: SupervisorState) -> str:
    reviews = state.get("critic_reviews", [])
    if not reviews:
        return "hitl"

    latest = reviews[-1]
    iterations = state.get("iteration_count", 0)

    if iterations >= 3:
        return "hitl"

    if latest["approved"]:
        return "hitl"
    else:
        return "supervisor"
