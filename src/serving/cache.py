"""Thin Redis wrapper for the serving layer.

WHY a wrapper (not raw redis-py calls):
  Centralizes the key-naming scheme + TTL policy in one place. The rest of
  the app doesn't need to know the string format — just calls
  `cache.get_score(account_id, model)`.
"""

from __future__ import annotations

import json
from typing import Any

import redis


class Cache:
    """Tiny domain-specific Redis wrapper.

    Key schema:
      score:{model}:{account_id}     TTL 300s  → risk_score (float)
      similar:{account_id}:k={k}     TTL 300s  → JSON of neighbor list

    5-minute TTL because model outputs can change after a retrain; longer
    TTL means stale scores. Tune per-environment.
    """

    def __init__(self, url: str = "redis://localhost:6379/0"):
        # decode_responses=True → get() returns str, not bytes
        self.r = redis.from_url(url, decode_responses=True)
        self.ttl_seconds = 300

    # ---- health --------------------------------------------------------
    def ping(self) -> bool:
        try:
            return self.r.ping()
        except redis.ConnectionError:
            return False

    # ---- score cache ---------------------------------------------------
    def get_score(self, account_id: int, model: str) -> float | None:
        v = self.r.get(f"score:{model}:{account_id}")
        return None if v is None else float(v)

    def set_score(self, account_id: int, model: str, score: float) -> None:
        self.r.setex(f"score:{model}:{account_id}", self.ttl_seconds, f"{score}")

    # ---- similar cache -------------------------------------------------
    def get_similar(self, account_id: int, k: int) -> list[dict[str, Any]] | None:
        v = self.r.get(f"similar:{account_id}:k={k}")
        return None if v is None else json.loads(v)

    def set_similar(self, account_id: int, k: int, neighbors: list[dict[str, Any]]) -> None:
        self.r.setex(
            f"similar:{account_id}:k={k}",
            self.ttl_seconds,
            json.dumps(neighbors),
        )
