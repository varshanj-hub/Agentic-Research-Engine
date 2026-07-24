from research_agent.nodes.citation_formatter import citation_formatter_node
from research_agent.state import initial_state


def _evidence(url: str, source: str = "research"):
    return {
        "source": source,
        "content": "some content",
        "citations": [url],
        "timestamp": "2026-01-01",
        "agent_metrics": {},
    }


def test_renumbers_and_drops_unused_sources():
    state = initial_state("q")
    state["draft_response"] = "Drug X works [2]. Also see [1] for background."
    state["collected_evidence"] = [
        _evidence("https://a.example"),   # [1] cited
        _evidence("https://b.example"),   # [2] cited
        _evidence("https://c.example"),   # [3] never cited -> dropped
    ]

    out = citation_formatter_node(state, {})

    assert "Sources:" in out["final_response"]
    assert len(out["formatted_citations"]) == 2
    assert "https://c.example" not in out["final_response"]


def test_no_citations_no_sources_block():
    state = initial_state("q")
    state["draft_response"] = "No citations here."
    state["collected_evidence"] = [_evidence("https://a.example")]

    out = citation_formatter_node(state, {})

    assert out["final_response"] == "No citations here."
    assert out["formatted_citations"] == []
