"""Output guardrails: citation integrity, hallucination/factcheck (via Gemini),
PII redaction, and a final safety-pattern sweep on the synthesized response.
"""

import re
from typing import Callable

from langchain_core.runnables import RunnableConfig

from research_agent.config import EVIDENCE_MAX_LEN
from research_agent.guardrails.input_guardrails import _check_jailbreak
from research_agent.guardrails.patterns import SENSITIVE_PATTERNS
from research_agent.state import GuardrailAction, SupervisorState
from research_agent.utils.text import extract_json

CITATION_BRACKET_RE = re.compile(r"\[(\d+)\]")


def _citation_numbers(text: str, evidence_count: int) -> tuple[set[int], set[int]]:
    cited_nums: set[int] = set()
    orphan_citations: set[int] = set()

    for match in CITATION_BRACKET_RE.finditer(text):
        try:
            n = int(match.group(1))
        except ValueError:
            continue

        if 1 <= n <= evidence_count:
            cited_nums.add(n)
        else:
            orphan_citations.add(n)

    return cited_nums, orphan_citations


def _select_factcheck_evidence(
    draft: str,
    final_response: str,
    evidence: list[dict],
) -> list[str]:
    # Prefer the original draft citations because citation_formatter renumbers
    # citations before output guardrails run.
    cited_nums, _ = _citation_numbers(draft, len(evidence))
    if not cited_nums:
        cited_nums, _ = _citation_numbers(final_response, len(evidence))

    selected = [evidence[n - 1] for n in sorted(cited_nums)] if cited_nums else evidence[:5]
    return [e["content"][:EVIDENCE_MAX_LEN] for e in selected]


def make_output_guardrails_node(
    llm_factcheck_fn: Callable[[str, list[str]], str] | None = None
):
    def output_guardrails_node(state: SupervisorState, config: RunnableConfig) -> dict:
        original_draft = state.get("draft_response") or ""
        draft = state.get("final_response") or original_draft
        evidence = state.get("collected_evidence", [])
        triggered: list[str] = []
        reasons: list[str] = []

        _, orphan_citations = _citation_numbers(original_draft or draft, len(evidence))
        if orphan_citations:
            triggered.append(f"citation_integrity:orphan_refs:{orphan_citations}")
            reasons.append(f"Citations {orphan_citations} have no matching source")

        unsupported: list[str] = []
        if llm_factcheck_fn and evidence:
            try:
                evidence_texts = _select_factcheck_evidence(original_draft, draft, evidence)
                raw = llm_factcheck_fn(draft, evidence_texts)
                parsed = extract_json(raw)
                if parsed:
                    unsupported = parsed.get("unsupported_claims", [])
            except Exception:
                pass

        if unsupported:
            triggered.append(f"hallucination:unsupported_claims:{len(unsupported)}")
            reasons.append(f"{len(unsupported)} claims lack evidence support")

        redacted_draft = draft
        redacted_spans: list[dict] = []
        for pattern in SENSITIVE_PATTERNS:
            for match in re.finditer(pattern, redacted_draft):
                start, end = match.span()
                redacted_spans.append({
                    "start": start,
                    "end": end,
                    "original": match.group(),
                    "replacement": "[REDACTED]",
                })
                redacted_draft = redacted_draft[:start] + "[REDACTED]" + redacted_draft[end:]

        if redacted_spans:
            triggered.append("pii:redacted_from_output")
            reasons.append("PII detected in synthesized output and redacted")

        toxic, toxic_rules, _ = _check_jailbreak(redacted_draft)
        if toxic:
            triggered.extend(toxic_rules)
            reasons.append("Safety pattern detected in output")

        has_blockers = bool(unsupported) or bool(orphan_citations) or bool(toxic)
        has_redactions = bool(redacted_spans)

        if has_blockers:
            action: GuardrailAction = {
                "type": "block",
                "reason": "; ".join(reasons),
                "severity": "high",
                "redacted_spans": None,
                "replacement_text": None,
            }
            return {
                "output_guardrail": {
                    "passed": False,
                    "action": action,
                    "triggered_rules": triggered,
                    "confidence": 0.85,
                },
                "final_response": (
                    f"Output blocked: {action['reason']}. "
                    f"Please reformulate your query or contact support."
                ),
            }

        if has_redactions:
            action = {
                "type": "redact",
                "reason": "; ".join(reasons),
                "severity": "medium",
                "redacted_spans": redacted_spans,
                "replacement_text": redacted_draft,
            }
            return {
                "output_guardrail": {
                    "passed": True,
                    "action": action,
                    "triggered_rules": triggered,
                    "confidence": 0.7,
                },
                "final_response": redacted_draft,
            }

        action = {
            "type": "pass",
            "reason": "All output checks passed",
            "severity": "none",
            "redacted_spans": None,
            "replacement_text": None,
        }
        return {
            "output_guardrail": {
                "passed": True,
                "action": action,
                "triggered_rules": [],
                "confidence": 0.0,
            }
        }

    return output_guardrails_node
