"""Evidence collector: merges research + web evidence and runs pairwise
conflict detection (capped at MAX_CONFLICT_PAIRS to bound O(n^2) cost)."""

from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.config import MAX_CONFLICT_PAIRS
from research_agent.state import ConflictRecord, Evidence, SupervisorState
from research_agent.utils.text import extract_json

CONFLICT_DETECTION_PROMPT = """You are comparing two pieces of evidence about the same query to detect contradictions.

Query: {query}

Evidence A (source: {source_a}, date: {date_a}):
{content_a}

Evidence B (source: {source_b}, date: {date_b}):
{content_b}

Determine if these two pieces of evidence conflict. Respond ONLY with JSON:
{{
  "conflict_detected": true/false,
  "conflict_type": "factual_contradiction" | "outdated_vs_current" | "partial_overlap" | "unverifiable" | null,
  "claim_a": "the specific claim from A, one sentence",
  "claim_b": "the specific claim from B, one sentence",
  "reasoning": "one sentence explaining the relationship"
}}

Rules:
- "factual_contradiction": A and B make mutually exclusive factual claims
- "outdated_vs_current": both were true at different times, but one is now stale
- "partial_overlap": they discuss the same topic but don't actually conflict
- "unverifiable": can't determine conflict from the text given
- If they simply agree, set conflict_detected to false
- Be conservative: only flag true contradictions
"""


def _likely_related(ev_a: Evidence, ev_b: Evidence, threshold: float = 0.3) -> bool:
    words_a = set(ev_a["content"].lower().split())
    words_b = set(ev_b["content"].lower().split())
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
    return overlap >= threshold


def detect_conflict(
    evidence_a: Evidence,
    evidence_b: Evidence,
    query: str,
    llm_call_fn: Callable[[str], str],
) -> ConflictRecord | None:
    if not _likely_related(evidence_a, evidence_b):
        return None

    prompt = CONFLICT_DETECTION_PROMPT.format(
        query=query,
        source_a=evidence_a["source"], date_a=evidence_a["timestamp"],
        content_a=evidence_a["content"][:1500],
        source_b=evidence_b["source"], date_b=evidence_b["timestamp"],
        content_b=evidence_b["content"][:1500],
    )
    try:
        raw = llm_call_fn(prompt)
        result = extract_json(raw)
        if result is None:
            return None
    except Exception:
        return None

    if not result.get("conflict_detected"):
        return None

    return {
        "claim_a": result.get("claim_a", ""),
        "claim_b": result.get("claim_b", ""),
        "source_a": evidence_a["source"],
        "source_b": evidence_b["source"],
        "conflict_type": result.get("conflict_type", "unverifiable"),
        "resolution": None,
        "resolved_by": None,
    }


def make_evidence_collector_node(llm_call_fn: Callable[[str], str]):
    def evidence_collector_node(state: SupervisorState, config: RunnableConfig) -> dict:
        query = state["user_query"]
        all_evidence = state.get("research_findings", []) + state.get("web_results", [])
        conflicts: list[ConflictRecord] = []

        pair_count = 0
        for i, ev_a in enumerate(all_evidence):
            for ev_b in all_evidence[i + 1:]:
                if ev_a["source"] == ev_b["source"]:
                    continue
                if pair_count >= MAX_CONFLICT_PAIRS:
                    break
                conflict = detect_conflict(ev_a, ev_b, query, llm_call_fn)
                if conflict:
                    conflicts.append(conflict)
                pair_count += 1
            if pair_count >= MAX_CONFLICT_PAIRS:
                break

        return {
            "collected_evidence": all_evidence,
            "conflicts": conflicts,
        }

    return evidence_collector_node
