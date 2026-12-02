"""Tiny in-process rate limiter for the public demo (one server process, so memory is enough)."""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """At most `per_client` requests per `window_s` per client, and `daily` in total per 24 h."""

    def __init__(self, per_client: int, window_s: float, daily: int, clock=time.monotonic):
        self.per_client, self.window_s, self.daily = per_client, window_s, daily
        self.clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque] = {}
        self._day: deque = deque()

    def check(self, client: str) -> str | None:
        """None if allowed (and counted), else a message for the user."""
        now = self.clock()
        with self._lock:
            while self._day and now - self._day[0] > 86400:
                self._day.popleft()
            if len(self._day) >= self.daily:
                return "The demo has reached today's question limit. Please try again tomorrow."
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] > self.window_s:
                hits.popleft()
            if len(hits) >= self.per_client:
                wait = int(self.window_s - (now - hits[0])) + 1
                return f"Too many questions in a short time. Please wait {wait} s."
            hits.append(now)
            self._day.append(now)
            if len(self._hits) > 10000:  # forget idle clients
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] <= self.window_s}
            return None


def from_env(value: str | None, daily: str | None) -> RateLimiter | None:
    """WERKFLOW_RATE_LIMIT="8/60" (8 per 60 s per client); WERKFLOW_DAILY_LIMIT="500". Unset = no limit."""
    if not value:
        return None
    n, window = value.split("/")
    return RateLimiter(int(n), float(window), int(daily or 10**9))
