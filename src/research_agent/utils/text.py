"""Text utilities shared across nodes: truncation and schema-agnostic JSON extraction."""

import json
import re

from research_agent.config import EVIDENCE_MAX_LEN


def truncate(text: str, max_len: int = EVIDENCE_MAX_LEN) -> str:
    """Single source of truth for all evidence truncation."""
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "..."


def extract_json(raw: str) -> dict | None:
    """Schema-agnostic JSON extraction from LLM output.

    Handles: fenced ```json blocks, leading/trailing prose around the JSON,
    and plain JSON. Returns None if nothing parseable is found.
    """
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None
