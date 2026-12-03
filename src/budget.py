"""Shared cap on language-model calls for the public online demo.

Everyone who opens the public link uses the same Groq key. LlmBudget keeps the number of LLM-backed answers
under an hourly and a daily limit (sliding windows, shared by all visitors of one server process). Over the
limit the app answers from the deterministic template instead: same evidence and numbers, plainer wording.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class LlmBudget:
    def __init__(self, per_hour: int, per_day: int, clock=time.time):
        self.per_hour, self.per_day, self.clock = per_hour, per_day, clock
        self._calls: deque[float] = deque()            # timestamps of granted calls, oldest first
        self._lock = threading.Lock()                   # Streamlit runs each visitor in its own thread

    def take(self) -> bool:
        """Grant one call if both limits allow it (and count it); refused calls are not counted."""
        with self._lock:
            now = self.clock()
            while self._calls and self._calls[0] <= now - 86400:
                self._calls.popleft()
            last_hour = sum(1 for t in self._calls if t > now - 3600)
            if last_hour >= self.per_hour or len(self._calls) >= self.per_day:
                return False
            self._calls.append(now)
            return True
