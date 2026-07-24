"""Citation formatter node: renumbers [N] citations to only the ones actually
cited (dropping unused evidence from the bibliography) and appends a Sources list."""

import re

from langchain_core.runnables import RunnableConfig

from research_agent.state import SupervisorState

CITATION_BRACKET_RE = re.compile(r"\[(\d+)\]")


def citation_formatter_node(state: SupervisorState, config: RunnableConfig) -> dict:
    draft = state.get("draft_response", "")
    evidence = state.get("collected_evidence", [])

    cited_nums: set[int] = set()
    for match in CITATION_BRACKET_RE.finditer(draft):
        try:
            n = int(match.group(1))
            if 1 <= n <= len(evidence):
                cited_nums.add(n)
        except ValueError:
            continue

    formatted_citations = []
    num_to_bib = {}
    for i, n in enumerate(sorted(cited_nums), 1):
        ev = evidence[n - 1]
        source = ev["source"]
        url = ev["citations"][0] if ev["citations"] else "no URL"
        bib_entry = f"[{i}] {source.upper()}: {url} (dated {ev['timestamp']})"
        formatted_citations.append(bib_entry)
        num_to_bib[n] = i

    def replace_citations(match):
        original_n = int(match.group(1))
        if original_n in num_to_bib:
            return f"[{num_to_bib[original_n]}]"
        return match.group(0)

    final_draft = CITATION_BRACKET_RE.sub(replace_citations, draft)

    if formatted_citations:
        final_text = final_draft + "\n\n---\nSources:\n" + "\n".join(formatted_citations)
    else:
        final_text = final_draft

    return {
        "final_response": final_text,
        "formatted_citations": formatted_citations,
    }
