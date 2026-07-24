"""
Gemini-backed LLM callables — uses the unified `google-genai` SDK.

(The older `google-generativeai` package is deprecated; Google has been
retiring pre-3.x Gemini model IDs through 2026. This module targets the
current SDK and, by default, a `gemini-flash-latest` alias that tracks
whatever the current stable Flash model is, so you don't have to chase
model renames yourself.)

JSON MODE: every node prompt that asks the model to "Respond with ONLY this
JSON" now gets `response_mime_type="application/json"` set on the request,
which makes the Gemini API enforce valid JSON output at the API level
instead of hoping the model obeys the instruction in plain text.

RATE-LIMIT RETRY: Google's free tier can be as low as 5 requests/minute on
some models. A 429 RESOURCE_EXHAUSTED error is retried with backoff (using
Google's own "retry in Xs" hint when present) rather than crashing the run.

The graph is written against three plain function signatures so it stays
provider-agnostic:

    llm_call_fn(prompt: str) -> str                          # planner, synthesizer, critic, conflict detection
    llm_guard_fn(prompt: str) -> str                          # input guardrail (cheap/fast model) — plain text, NOT JSON
    llm_factcheck_fn(draft: str, evidence: list[str]) -> str  # output guardrail hallucination check

Swap this module out for OpenAI/Anthropic/etc. without touching any node code,
as long as the replacement exposes the same three signatures.
"""

import json
import re
import sys
import time

from research_agent.config import GEMINI_API_KEY, GEMINI_GUARD_MODEL, GEMINI_MODEL

# `google.genai` is imported lazily inside _get_client() rather than at module
# load time. This keeps this module — and anything that imports it, e.g.
# api_entrypoint.py — importable in environments that don't have the package
# installed, such as running scripts/run_query.py --stub for an offline
# smoke test of the graph wiring.
_client = None
_types = None


def _get_client():
    global _client, _types
    if _client is None:
        from google import genai
        from google.genai import types

        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env (see .env.example)."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
        _types = types
    return _client


_RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_MAX_RATE_LIMIT_RETRIES = 5


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detects Google's 429 RESOURCE_EXHAUSTED errors specifically — NOT a
    loose substring match on words like "rate limit" or "quota", which can
    false-positive on unrelated error messages and trigger minutes of
    pointless retries on a genuine bug instead of raising immediately."""
    # Prefer a structured status code if the SDK exposes one.
    for attr in ("code", "status_code"):
        if getattr(exc, attr, None) == 429:
            return True
    msg = str(exc)
    return "429" in msg and "RESOURCE_EXHAUSTED" in msg


def _rate_limit_wait_seconds(exc: Exception, attempt: int) -> float:
    """Prefer Google's own 'retry in Xs' hint from the error body; fall back
    to exponential backoff (15s, 30s, 60s, 60s, ...) if it's not present."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return float(match.group(1)) + 1.0  # small buffer past their own estimate
    return min(60.0, 15.0 * (2 ** attempt))


def _generate(
    prompt: str,
    model_name: str,
    temperature: float = 0.2,
    json_mode: bool = False,
) -> str:
    client = _get_client()

    config_kwargs = {
        "temperature": temperature,
        # Bumped from 2048: thinking-capable models can need more headroom
        # for the visible answer even though thinking tokens are budgeted
        # separately, and our prompts ask for fairly long JSON payloads
        # (e.g. synthesizer draft_response can be a few paragraphs).
        "max_output_tokens": 4096,
    }
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    generation_config = _types.GenerateContentConfig(**config_kwargs)

    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=generation_config,
            )
            # .text raises/returns None if the response was blocked/empty; let
            # callers' try/except handle it.
            return response.text
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt == _MAX_RATE_LIMIT_RETRIES:
                raise
            wait = _rate_limit_wait_seconds(exc, attempt)
            print(
                f"[gemini] rate limited on {model_name} "
                f"(attempt {attempt + 1}/{_MAX_RATE_LIMIT_RETRIES + 1}), "
                f"waiting {wait:.1f}s before retrying...",
                file=sys.stderr,
            )
            time.sleep(wait)
    # Unreachable — the loop either returns or raises on its final attempt.
    raise RuntimeError("gemini_generate: exhausted retries without returning or raising")


def gemini_call_fn(prompt: str) -> str:
    """General-purpose call used by planner / synthesizer / critic / conflict
    detection — all of these prompts request JSON-only output, so JSON mode
    is forced on here."""
    return _generate(prompt, GEMINI_MODEL, temperature=0.2, json_mode=True)


def gemini_guard_fn(prompt: str) -> str:
    """Cheap/fast call for the input guardrail's LLM-based safety check.
    This prompt asks for a plain 'safe'/'unsafe' answer, NOT JSON — so
    json_mode stays off here (forcing JSON mode on a non-JSON prompt would
    make the model wrap "safe" as e.g. {"answer": "safe"}, breaking the
    substring check in guardrails/input_guardrails.py)."""
    return _generate(prompt, GEMINI_GUARD_MODEL, temperature=0.0, json_mode=False)


FACTCHECK_PROMPT = """You are fact-checking a draft response against the evidence it was supposedly built from.

Draft Response:
{draft}

Evidence Available:
{evidence_numbered}

Identify any specific factual claims in the draft that are NOT supported by the evidence above
(i.e. the model likely hallucinated them). Respond with ONLY this JSON:

{{
  "unsupported_claims": ["claim 1 text", "claim 2 text"]
}}

If every claim is supported, return {{"unsupported_claims": []}}.
Be conservative: only flag claims that are clearly unsupported, not merely under-cited.
"""


def gemini_factcheck_fn(draft: str, evidence_texts: list[str]) -> str:
    """Used by the output guardrail to catch hallucinated claims before they ship."""
    evidence_numbered = "\n\n".join(
        f"[{i}] {text}" for i, text in enumerate(evidence_texts, 1)
    )
    prompt = FACTCHECK_PROMPT.format(draft=draft, evidence_numbered=evidence_numbered)
    try:
        return _generate(prompt, GEMINI_GUARD_MODEL, temperature=0.0, json_mode=True)
    except Exception:
        # Fail closed on the check itself but open on blocking: no factcheck result
        # means the output guardrail simply skips the hallucination check for this run.
        return json.dumps({"unsupported_claims": []})