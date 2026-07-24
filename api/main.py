"""
Optional FastAPI wrapper around run_research_query().

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI
from pydantic import BaseModel

from research_agent.api_entrypoint import run_research_query  # noqa: E402

app = FastAPI(title="Research Agent API")


class QueryRequest(BaseModel):
    query: str
    use_langfuse: bool = True


class QueryResponse(BaseModel):
    result: dict | None = None
    cached: bool = False
    run_id: str | None = None
    error: str | None = None


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    outcome = run_research_query(req.query, use_langfuse=req.use_langfuse)
    return QueryResponse(**outcome)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
