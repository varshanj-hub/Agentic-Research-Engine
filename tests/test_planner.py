import json

from research_agent.nodes.planner import make_planner_node
from research_agent.state import initial_state


def stub_llm_good(prompt: str) -> str:
    return json.dumps({
        "plan": [
            {
                "step_id": "1",
                "sub_query": "current status of drug X",
                "rationale": "recency",
                "target_agents": ["web_search"],
            }
        ]
    })


def stub_llm_broken(prompt: str) -> str:
    return "not json at all"


def test_planner_validates_good_plan():
    node = make_planner_node(stub_llm_good)
    out = node(initial_state("test query"), {})
    assert len(out["plan"]) == 1
    assert out["plan"][0]["target_agents"] == ["web_search"]


def test_planner_falls_back_on_broken_json():
    node = make_planner_node(stub_llm_broken)
    out = node(initial_state("test query"), {})
    assert out["plan"][0]["step_id"] == "fallback"
    assert out["plan"][0]["target_agents"] == ["both"]


def test_planner_falls_back_on_exception():
    def raising_llm(prompt):
        raise RuntimeError("provider down")

    node = make_planner_node(raising_llm)
    out = node(initial_state("test query"), {})
    assert out["plan"][0]["step_id"] == "fallback"
