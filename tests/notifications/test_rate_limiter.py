"""Tests for RateLimiter."""

from __future__ import annotations

import time
from unittest.mock import patch

from qracer.notifications.rate_limiter import RateLimiter


class TestRateLimiter:
    def test_allows_up_to_max(self):
        rl = RateLimiter(max_per_minute=3)
        assert rl.allow("chat1")
        assert rl.allow("chat1")
        assert rl.allow("chat1")
        assert not rl.allow("chat1")

    def test_separate_keys(self):
        rl = RateLimiter(max_per_minute=1)
        assert rl.allow("chat1")
        assert rl.allow("chat2")
        assert not rl.allow("chat1")
        assert not rl.allow("chat2")

    def test_window_expires(self):
        rl = RateLimiter(max_per_minute=1)
        with patch("qracer.notifications.rate_limiter.time") as mock_time:
            mock_time.monotonic.return_value = 100.0
            assert rl.allow("chat1")
            assert not rl.allow("chat1")

            mock_time.monotonic.return_value = 161.0
            assert rl.allow("chat1")

    def test_min_max_is_one(self):
        rl = RateLimiter(max_per_minute=0)
        assert rl.max_per_minute == 1

    def test_reset_key(self):
        rl = RateLimiter(max_per_minute=1)
        assert rl.allow("chat1")
        assert not rl.allow("chat1")
        rl.reset("chat1")
        assert rl.allow("chat1")

    def test_reset_all(self):
        rl = RateLimiter(max_per_minute=1)
        assert rl.allow("chat1")
        assert rl.allow("chat2")
        rl.reset()
        assert rl.allow("chat1")
        assert rl.allow("chat2")
