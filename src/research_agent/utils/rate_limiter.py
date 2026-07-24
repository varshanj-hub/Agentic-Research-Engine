"""Simple minimum-interval rate limiter for LLM calls."""

import threading
import time
from typing import Callable


class RateLimiter:
    """Enforces a minimum interval between successive calls to a wrapped function.

    Thread-safe via a lock; suitable for gating LLM calls made from parallel
    LangGraph nodes so you don't blow past provider rate limits.
    """

    def __init__(self, min_interval_sec: float = 1.0):
        self.min_interval = min_interval_sec
        self.last_call = 0.0
        self._lock = threading.Lock()

    def __call__(self, fn: Callable) -> Callable:
        def wrapped(*args, **kwargs):
            with self._lock:
                elapsed = time.time() - self.last_call
                if elapsed < self.min_interval:
                    time.sleep(self.min_interval - elapsed)
                self.last_call = time.time()
            return fn(*args, **kwargs)

        return wrapped
