"""Thread-safe sliding-window rate limiter with bounded memory usage.

Prevents abuse and protects Gemini/Groq API quota and SQLite write throughput
without external dependencies (for multi-replica deployments, swap this for
Redis or API-gateway rate limiting).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window limiter with automatic stale-key eviction."""

    def __init__(self, *, max_keys: int = 10_000) -> None:
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._last_cleanup = time.monotonic()

    def _evict_stale(self, now: float, window_seconds: int) -> None:
        cutoff = now - window_seconds
        empty_keys = []
        for key, dq in self._buckets.items():
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                empty_keys.append(key)
        for key in empty_keys:
            self._buckets.pop(key, None)

        # Hard cap protects memory if a flood uses randomized source IPs/keys
        if len(self._buckets) > self._max_keys:
            excess = len(self._buckets) - self._max_keys
            oldest = sorted(self._buckets.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
            for key, _ in oldest[:excess]:
                self._buckets.pop(key, None)
        self._last_cleanup = now

    def check(self, key: str, *, limit: int, window_seconds: int) -> RateLimitResult:
        if limit <= 0 or window_seconds <= 0:
            return RateLimitResult(allowed=True, limit=limit, remaining=limit, retry_after_seconds=0)

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            if (now - self._last_cleanup) >= window_seconds or len(self._buckets) > self._max_keys:
                self._evict_stale(now, window_seconds)

            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(1, math.ceil((dq[0] + window_seconds) - now))
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            dq.append(now)
            remaining = max(0, limit - len(dq))
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=remaining,
                retry_after_seconds=0,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._last_cleanup = time.monotonic()
