"""Synthesizer node: turns collected evidence + detected conflicts into a
draft response with inline [N] citations, via an LLM call."""

from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.config import EVIDENCE_MAX_LEN
from research_agent.state import ConflictRecord, Evidence, SupervisorState
from research_agent.utils.text import extract_json

SYNTHESIZER_PROMPT = """You are synthesizing evidence into a coherent, accurate response.

User Query: {query}

Evidence (cite using [N] where N is the evidence number):
{evidence_numbered}

Detected Conflicts — you MUST address these explicitly:
{conflicts_text}

Instructions:
1. Resolve each conflict by preferring more recent or higher-credibility sources; if unresolvable, present both sides with caveats
2. Cite sources inline using [N] format only
3. If evidence is insufficient, state what is unknown rather than hallucinating
4. Structure clearly with paragraphs or bullet points as appropriate

Respond with ONLY this JSON:
{{
  "draft_response": "your synthesized answer with [N] inline citations",
  "resolution_notes": ["how conflict 1 was handled", "how conflict 2 was handled"],
  "confidence": 0.0-1.0
}}
"""


def _format_evidence_numbered(evidence: list[Evidence]) -> str:
    lines = []
    for i, ev in enumerate(evidence, 1):
        lines.append(
            f"[{i}] Source: {ev['source']} | Date: {ev['timestamp']}\n"
            f"{ev['content'][:EVIDENCE_MAX_LEN]}"
        )
    return "\n\n".join(lines)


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


def make_synthesizer_node(llm_call_fn: Callable[[str], str]):
    def synthesizer_node(state: SupervisorState, config: RunnableConfig) -> dict:
        query = state["user_query"]
        evidence = state.get("collected_evidence", [])
        conflicts = state.get("conflicts", [])

        prompt = SYNTHESIZER_PROMPT.format(
            query=query,
            evidence_numbered=_format_evidence_numbered(evidence),
            conflicts_text=_format_conflicts(conflicts),
        )

        raw = llm_call_fn(prompt)
        result = extract_json(raw)

        if result is None:
            fallback = "Based on the available evidence:\n\n" + "\n\n".join(
                f"[{i + 1}] {e['content'][:EVIDENCE_MAX_LEN]}" for i, e in enumerate(evidence)
            )
            return {
                "draft_response": fallback,
                "conflicts": conflicts,
            }

        updated_conflicts = list(conflicts)
        for i, note in enumerate(result.get("resolution_notes", [])):
            if i < len(updated_conflicts):
                updated_conflicts[i]["resolution"] = note
                updated_conflicts[i]["resolved_by"] = "synthesizer"

        return {
            "draft_response": result["draft_response"],
            "conflicts": updated_conflicts,
        }

    return synthesizer_node
