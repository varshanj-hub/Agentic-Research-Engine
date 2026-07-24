#!/usr/bin/env python3
"""
CLI entrypoint.

Usage:
    python scripts/run_query.py "What are the latest treatments for Alzheimer's disease?"
    python scripts/run_query.py "..." --stub            # run fully offline with stub LLM/search (no API keys needed)
    python scripts/run_query.py "..." --auto-approve     # skip the interactive HITL prompt, auto-approve (scripted/CI runs)
    python scripts/run_query.py "..." --no-hitl          # old behavior: don't resume the interrupt, just print it and exit

By default (no HITL flags), a real run will pause partway through and ask
you, right here in the terminal, to approve/reject/request-rework on the
draft answer — that's the human-in-the-loop review step, not a bug.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from research_agent.api_entrypoint import run_research_query  # noqa: E402


def stub_llm(prompt: str) -> str:
    """Offline stand-in for gemini_call_fn — lets you smoke-test the graph
    wiring without spending API calls or needing GEMINI_API_KEY set.

    NOTE: matches on distinctive lead-in phrases from each prompt template
    (see nodes/planner.py, nodes/evidence_collector.py, nodes/synthesizer.py,
    nodes/critic.py), not single keywords. Single keywords like "conflict" or
    "review" appear in more than one prompt template (e.g. the synthesizer
    prompt's "Detected Conflicts" section also contains the word "conflict"),
    so naive keyword matching misroutes prompts to the wrong branch.
    """
    lowered = prompt.lower()
    if "you are a research planner" in lowered:
        return json.dumps({
            "plan": [
                {
                    "step_id": "1",
                    "sub_query": "latest Alzheimer's treatments 2025 2026",
                    "rationale": "Find current treatments",
                    "target_agents": ["web_search"],
                },
                {
                    "step_id": "2",
                    "sub_query": "lecanemab donanemab clinical trials",
                    "rationale": "Find drug efficacy data",
                    "target_agents": ["both"],
                },
            ]
        })
    elif "comparing two pieces of evidence" in lowered:
        return json.dumps({
            "conflict_detected": False, "conflict_type": None,
            "claim_a": "", "claim_b": "", "reasoning": "",
        })
    elif "you are synthesizing evidence" in lowered:
        return json.dumps({
            "draft_response": (
                "Recent Alzheimer's treatments include lecanemab and donanemab, "
                "both amyloid-targeting antibodies [1][2]."
            ),
            "resolution_notes": [],
            "confidence": 0.85,
        })
    elif "you are a critical reviewer" in lowered:
        return json.dumps({
            "approved": True, "score": 0.85, "issues": [], "issue_tags": [],
            "suggestions": [], "reasoning": "Well-sourced and accurate",
        })
    return json.dumps({"response": "ok"})


def stub_web_search(query: str) -> list[dict]:
    return [{
        "title": f"Web result for: {query}",
        "snippet": f"This is a stub web search result about {query}.",
        "url": f"https://example.com/search?q={query.replace(' ', '+')}",
        "date": datetime.now(timezone.utc).isoformat(),
    }]


def stub_arxiv(query: str) -> list[dict]:
    return [{
        "title": f"arXiv paper on: {query}",
        "summary": f"Stub abstract discussing {query}.",
        "published": "2026-01-01",
        "url": "https://arxiv.org/abs/2601.00001",
        "source": "arxiv",
    }]


def stub_openalex(query: str) -> list[dict]:
    return [{
        "title": f"OpenAlex work on: {query}",
        "summary": f"Stub abstract (reconstructed) discussing {query}.",
        "published": "2026",
        "url": "https://openalex.org/W0000000001",
        "citation_count": 12,
        "arxiv_id": "",
        "source": "openalex",
    }]


def interactive_hitl_callback(payload: dict) -> dict:
    """Prompts you in the terminal to approve/reject/request-rework on the
    draft answer. This is the actual human-in-the-loop step — the graph is
    paused (via LangGraph's interrupt()) until this function returns."""
    print("\n" + "=" * 70)
    print("HUMAN REVIEW REQUESTED  (iteration {})".format(payload.get("iteration")))
    print("=" * 70)
    print(f"Query: {payload.get('query')}")
    print(f"Critic score: {payload.get('critic_score')}")
    if payload.get("critic_issues"):
        print(f"Critic issues: {payload.get('critic_issues')}")
    if payload.get("critic_suggestions"):
        print(f"Critic suggestions: {payload.get('critic_suggestions')}")
    print("-" * 70)
    print("Draft response:\n")
    print(payload.get("draft"))
    print("-" * 70)

    while True:
        choice = input("Approve, reject, or request rework? [a/r/w]: ").strip().lower()
        if choice in ("a", "approve"):
            status = "approved"
            break
        elif choice in ("r", "reject"):
            status = "rejected"
            break
        elif choice in ("w", "rework", "needs_work"):
            status = "needs_work"
            break
        print("Please enter a, r, or w.")

    feedback = input("Optional feedback (press Enter to skip): ").strip() or None
    return {"status": status, "reviewer_id": "cli-user", "feedback": feedback}


def auto_approve_hitl_callback(payload: dict) -> dict:
    """Non-interactive: always approves. Useful for scripted/CI test runs."""
    return {"status": "approved", "reviewer_id": "auto", "feedback": None}


def main():
    parser = argparse.ArgumentParser(description="Run a query through the research agent graph.")
    parser.add_argument("query", help="The research question to ask.")
    parser.add_argument("--stub", action="store_true", help="Use stub LLM/web-search (no API keys needed).")
    parser.add_argument("--no-langfuse", action="store_true", help="Disable Langfuse tracing for this run.")
    parser.add_argument(
        "--auto-approve", action="store_true",
        help="Skip the interactive HITL prompt and auto-approve the draft (useful for scripted/CI runs).",
    )
    parser.add_argument(
        "--no-hitl", action="store_true",
        help="Don't auto-resume the HITL interrupt at all; print the raw interrupt payload and exit "
             "(old behavior, before resume support was added).",
    )
    args = parser.parse_args()

    kwargs = {"use_langfuse": not args.no_langfuse}
    if args.stub:
        kwargs["llm_call_fn"] = stub_llm
        kwargs["web_search_tool"] = stub_web_search
        kwargs["arxiv_tool"] = stub_arxiv
        kwargs["openalex_tool"] = stub_openalex
        kwargs["llm_guard_fn"] = None
        kwargs["llm_factcheck_fn"] = None
        kwargs["rate_limit_min_interval"] = 0

    if args.no_hitl:
        kwargs["hitl_callback"] = None
    elif args.auto_approve:
        kwargs["hitl_callback"] = auto_approve_hitl_callback
    else:
        kwargs["hitl_callback"] = interactive_hitl_callback

    outcome = run_research_query(args.query, **kwargs)

    result = outcome.get("result") or {}
    final_response = result.get("final_response")

    if outcome.get("run_id"):
        print(f"Run ID: {outcome['run_id']}")

    if final_response:
        print("\n" + "=" * 70)
        print("FINAL RESPONSE")
        print("=" * 70)
        print(final_response)
        print()
    else:
        # No final answer yet (error, unresolved interrupt, or --no-hitl) —
        # dump the full outcome so you can see exactly what happened.
        print(json.dumps(outcome, indent=2, default=str))


if __name__ == "__main__":
    main()
