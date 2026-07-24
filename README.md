# Agentic-Research-Engine

Agentic-Research-Engine is a multi-agent research workflow built with LangGraph.
It plans a question, gathers academic and web evidence, synthesizes an answer,
runs critique and guardrail checks, and pauses for human review before producing
the final cited response.

## What It Does

- Plans research steps for a user query.
- Searches academic sources through arXiv and OpenAlex.
- Searches the web through a pluggable web search provider, Tavily by default.
- Collects and checks evidence for conflicts.
- Synthesizes a cited draft answer.
- Runs a critic pass before human review.
- Supports human-in-the-loop approval, rejection, and rework.
- Formats citations and source lists.
- Runs output guardrails for citation integrity, PII redaction, and unsupported claims.
- Sends LangGraph/LangChain traces to Langfuse when credentials are configured.

## Architecture

```text
                           User Query
                                │
                                ▼
                     ┌────────────────────┐
                     │  Input Guardrails  │
                     └─────────┬──────────┘
                               │
                               ▼
                     ┌────────────────────┐
                     │     Supervisor     │
                     └─────────┬──────────┘
                               │
                               ▼
                     ┌────────────────────┐
                     │      Planner       │
                     └─────────┬──────────┘
                               │
                               ▼
        ┌─────────────────────────────────────────┐
        │     Research Agent + Web Search Agent   │
        └──────────────────┬──────────────────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Evidence Collector │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │    Synthesizer     │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │      Critic        │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │    Human Review    │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Citation Formatter │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Output Guardrails  │
                 └─────────┬──────────┘
                           │
                           ▼
                     Final Response
```

---

## Project Structure

```text
Agentic-Research-Engine/
│
├── .env.example                 # Environment variables template
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project configuration
├── README.md                    # Documentation
│
├── api/
│   └── main.py                  # FastAPI entry point
│
├── scripts/
│   └── run_query.py             # CLI execution script
│
├── src/
│   └── research_agent/
│       ├── api_entrypoint.py    # Internal API interface
│       ├── config.py            # Configuration management
│       ├── graph.py             # LangGraph workflow
│       ├── state.py             # Shared state definitions
│       │
│       ├── cache/               # Caching utilities
│       ├── guardrails/          # Input/output validation
│       ├── llm/                 # LLM providers & wrappers
│       ├── nodes/               # Agent node implementations
│       ├── observability/       # Logging & tracing
│       ├── tools/               # External tools & APIs
│       └── utils/               # Helper utilities
│
└── tests/                       # Unit & integration tests
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Fill in the keys you need:

```env
GEMINI_API_KEY=your-gemini-api-key
WEB_SEARCH_API_KEY=your-web-search-key
OPENALEX_API_KEY=your-openalex-api-key

LANGFUSE_PUBLIC_KEY=your-langfuse-public-key
LANGFUSE_SECRET_KEY=your-langfuse-secret-key
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

`LANGFUSE_BASE_URL` is also supported as an alias for `LANGFUSE_HOST`.

## Run From CLI

Offline smoke test, no external API calls:

```powershell
python scripts\run_query.py "What are the latest treatments for Alzheimer's disease?" --stub --auto-approve
```

Real run:

```powershell
python scripts\run_query.py "how ML models train?"
```

During a normal run, the CLI may pause for review:

```text
Approve, reject, or request rework? [a/r/w]:
```

Use:

- `a` to approve the draft.
- `r` to reject it.
- `w` to request another iteration.

For non-interactive runs:

```powershell
python scripts\run_query.py "how ML models train?" --auto-approve
```

To disable Langfuse tracing for a run:

```powershell
python scripts\run_query.py "how ML models train?" --no-langfuse
```

## Run As API

Start the FastAPI server:

```powershell
uvicorn api.main:app --reload
```

Send a query:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/query `
  -ContentType "application/json" `
  -Body '{"query":"how ML models train?"}'
```

## Observability

Langfuse is enabled by default when these are set in `.env`:

```env
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

Each CLI run prints a run id:

```text
Run ID: req-xxxxxxxxxxxx
```

Search that run id in Langfuse Traces. The run id is also attached as trace
metadata and as a tag.

## Tests

Run the full test suite:

```powershell
python -m pytest
```

Run a focused test file:

```powershell
python -m pytest tests\test_output_guardrails.py
```

## Configuration

Core settings live in `src/research_agent/config.py` and are loaded from `.env`.

Useful runtime knobs:

```env
RATE_LIMIT_MIN_INTERVAL_SEC=13
GRAPH_TIMEOUT_SEC=600
MAX_CONFLICT_PAIRS=8
MAX_PLAN_STEPS=4
EVIDENCE_MAX_LEN=1200
QUERY_CACHE_SIZE=128
```

Lower `RATE_LIMIT_MIN_INTERVAL_SEC` if your Gemini key has higher rate limits.
Raise `GRAPH_TIMEOUT_SEC` for slower, research-heavy runs.

## Data Sources

Academic search:

- arXiv for preprints.
- OpenAlex for broader scholarly metadata and citation counts.

Web search:

- Tavily by default.
- Any provider can be swapped in by passing a function with the same shape:

```python
Callable[[str], list[dict]]
```

## LLM Provider

The graph depends on three plain call signatures:

```python
llm_call_fn(prompt: str) -> str
llm_guard_fn(prompt: str) -> str
llm_factcheck_fn(draft: str, evidence: list[str]) -> str
```

The default implementation uses Gemini. You can replace it with another model
provider by implementing those same callables and passing them into
`run_research_query`.

## Guardrails

Input guardrails check for:

- Too-short or malformed queries.
- Jailbreak-style patterns.
- Sensitive values that should be redacted.

Output guardrails check for:

- Broken or orphan citations.
- Unsupported claims against cited evidence.
- PII in generated output.
- Unsafe output patterns.

The output fact-checker uses the evidence cited by the draft, so cited items
such as `[16]` are checked against evidence item 16 instead of only the first
few collected sources.

## Development Notes

- `graph.py` is the composition root for LangGraph.
- `api_entrypoint.py` is the public Python entrypoint.
- `scripts/run_query.py` is the easiest way to test the full workflow.
- `nodes/` contains one graph node per module.
- `tools/` contains replaceable search integrations.
- `observability/` contains Langfuse setup.

Keep behavior changes covered by focused tests in `tests/`.
