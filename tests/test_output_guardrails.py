import json

from research_agent.guardrails.output_guardrails import make_output_guardrails_node
from research_agent.state import initial_state


def _evidence_item(n: int) -> dict:
    return {
        "source": "web_search",
        "content": f"evidence item {n}",
        "citations": [f"https://example.com/{n}"],
        "timestamp": "2026-07-24T00:00:00+00:00",
        "agent_metrics": {},
    }


def test_factcheck_uses_original_cited_evidence_after_citation_renumbering():
    seen_evidence = []

    def factcheck_fn(draft: str, evidence_texts: list[str]) -> str:
        seen_evidence.extend(evidence_texts)
        return json.dumps({"unsupported_claims": []})

    state = initial_state("how ML models train?")
    state["draft_response"] = "Training uses optimization [16]."
    state["final_response"] = (
        "Training uses optimization [1].\n\n---\n"
        "Sources:\n[1] WEB_SEARCH: https://example.com/16"
    )
    state["collected_evidence"] = [_evidence_item(i) for i in range(1, 21)]

    out = make_output_guardrails_node(factcheck_fn)(state, {"configurable": {}})

    assert out["output_guardrail"]["passed"] is True
    assert seen_evidence == ["evidence item 16"]


def test_factcheck_falls_back_to_first_five_when_uncited():
    seen_evidence = []

    def factcheck_fn(draft: str, evidence_texts: list[str]) -> str:
        seen_evidence.extend(evidence_texts)
        return json.dumps({"unsupported_claims": []})

    state = initial_state("how ML models train?")
    state["draft_response"] = "Training uses optimization."
    state["final_response"] = "Training uses optimization."
    state["collected_evidence"] = [_evidence_item(i) for i in range(1, 8)]

    out = make_output_guardrails_node(factcheck_fn)(state, {"configurable": {}})

    assert out["output_guardrail"]["passed"] is True
    assert seen_evidence == [f"evidence item {i}" for i in range(1, 6)]
