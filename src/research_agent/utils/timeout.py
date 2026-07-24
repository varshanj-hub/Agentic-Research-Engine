"""Timeout wrappers: per-node (soft failure -> errors list) and per-graph (hard raise)."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from typing import Callable


def with_timeout(agent_fn: Callable, timeout_sec: float = 15.0) -> Callable:
    """Wrap a LangGraph node function with a hard timeout.

    On timeout, returns a partial-state update appending to `errors` rather
    than raising, so the graph can keep flowing (e.g. to HITL) instead of
    crashing the whole run.
    """

    def wrapped(state, config):
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(agent_fn, state, config)
            try:
                return future.result(timeout=timeout_sec)
            except FutureTimeoutError:
                return {
                    "errors": [{
                        "agent": agent_fn.__name__,
                        "error": f"Timeout after {timeout_sec}s",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }]
                }

    return wrapped


def invoke_with_timeout(graph, state, config, timeout_seconds: int = 120):
    """Hard timeout around a full graph.invoke() call. Raises TimeoutError."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(graph.invoke, state, config)
        try:
            return future.result(timeout=timeout_seconds)
        except FutureTimeoutError:
            raise TimeoutError(
                f"Graph execution exceeded {timeout_seconds}s. "
                f"Possible causes: Critic<->Supervisor loop, slow external APIs, or LLM latency."
            )
