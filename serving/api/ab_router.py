"""
A/B traffic router.

Routes requests to model v1 or v2 based on:
  1. Explicit header X-Model-Version (for testing/debugging)
  2. Weighted random split (configurable at runtime)
  3. Sticky sessions via X-Session-ID header (same user always hits same model)
"""

import hashlib
import random
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class RouterConfig:
    v1_weight: float = 0.70   # 70% traffic to stable baseline
    v2_weight: float = 0.30   # 30% traffic to challenger
    sticky_sessions: bool = True

    def __post_init__(self):
        assert abs(self.v1_weight + self.v2_weight - 1.0) < 1e-6, \
            "Traffic weights must sum to 1.0"


class ABRouter:
    """Thread-safe A/B router with optional sticky sessions."""

    HEADER_OVERRIDE = "X-Model-Version"   # v1 or v2
    HEADER_SESSION = "X-Session-ID"

    def __init__(self, config: RouterConfig | None = None):
        self._config = config or RouterConfig()
        self._lock = Lock()
        self._counters: dict[str, int] = {"v1": 0, "v2": 0}

    @property
    def config(self) -> RouterConfig:
        return self._config

    def route(self, headers: dict) -> str:
        """
        Determine which model version should handle this request.

        Returns 'v1' or 'v2'.
        """
        # 1. Explicit override header (useful for testing)
        override = headers.get(self.HEADER_OVERRIDE, "").strip().lower()
        if override in ("v1", "v2"):
            return override

        # 2. Sticky session: hash session ID deterministically
        session_id = headers.get(self.HEADER_SESSION, "")
        if self._config.sticky_sessions and session_id:
            return self._hash_route(session_id)

        # 3. Weighted random
        return self._weighted_random()

    def _hash_route(self, session_id: str) -> str:
        digest = hashlib.sha256(session_id.encode()).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF   # 0.0 – 1.0
        return "v1" if bucket < self._config.v1_weight else "v2"

    def _weighted_random(self) -> str:
        return random.choices(
            ["v1", "v2"],
            weights=[self._config.v1_weight, self._config.v2_weight],
        )[0]

    def update_weights(self, v1_weight: float, v2_weight: float):
        with self._lock:
            self._config.v1_weight = v1_weight
            self._config.v2_weight = v2_weight

    def get_stats(self) -> dict:
        with self._lock:
            total = sum(self._counters.values()) or 1
            return {
                "config": {
                    "v1_weight": self._config.v1_weight,
                    "v2_weight": self._config.v2_weight,
                    "sticky_sessions": self._config.sticky_sessions,
                },
                "counters": dict(self._counters),
                "observed_ratio": {
                    v: c / total for v, c in self._counters.items()
                },
            }

    def increment(self, version: str):
        with self._lock:
            self._counters[version] = self._counters.get(version, 0) + 1
