"""
Simple in-process query cache sitting in front of the Supervisor, so repeated
identical queries (case/whitespace-insensitive) skip the whole graph.

Implemented as a class (rather than module-level globals) so it can be
instantiated per-app, reset in tests, or later swapped for a Redis-backed
version without touching call sites.
"""

import threading


class QueryCache:
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self._store: dict[str, dict] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(query: str) -> str:
        return query.strip().lower()

    def get(self, query: str) -> dict | None:
        with self._lock:
            return self._store.get(self._key(query))

    def set(self, query: str, result: dict) -> None:
        with self._lock:
            if len(self._store) >= self.max_size:
                # Evict the oldest half (simple FIFO-ish eviction, not true LRU).
                for k in list(self._store.keys())[: self.max_size // 2]:
                    del self._store[k]
            self._store[self._key(query)] = result

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)
