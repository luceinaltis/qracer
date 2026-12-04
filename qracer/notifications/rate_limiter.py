"""Simple token-bucket rate limiter for outbound Telegram messages."""

from __future__ import annotations

import time
from collections import defaultdict


class RateLimiter:
    """Per-key token-bucket rate limiter.

    Tracks send timestamps per key (e.g. chat_id) and rejects sends
    that would exceed *max_per_minute*.
    """

    def __init__(self, max_per_minute: int = 20) -> None:
        self._max = max(1, max_per_minute)
        self._timestamps: dict[str, list[float]] = defaultdict(list)

    @property
    def max_per_minute(self) -> int:
        return self._max

    def allow(self, key: str) -> bool:
        """Return True if a send is allowed for *key*, and record it."""
        now = time.monotonic()
        cutoff = now - 60.0
        timestamps = self._timestamps[key]
        self._timestamps[key] = [t for t in timestamps if t > cutoff]
        if len(self._timestamps[key]) >= self._max:
            return False
        self._timestamps[key].append(now)
        return True

    def reset(self, key: str | None = None) -> None:
        """Clear tracked timestamps for *key*, or all keys if None."""
        if key is None:
            self._timestamps.clear()
        else:
            self._timestamps.pop(key, None)
