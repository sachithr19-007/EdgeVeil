"""Small bounded duplicate-message filter for MQTT (Module 9)."""

from __future__ import annotations

import time
from collections import OrderedDict
from threading import RLock
from typing import Callable, Optional


class MessageDeduplicator:
    """Remember recent message keys for a short window.

    Old keys are dropped after ``window_seconds`` or when the store reaches
    ``max_entries``. The store is bounded so a busy broker cannot use unbounded
    memory on a Raspberry Pi 4B.
    """

    def __init__(
        self,
        window_seconds: float = 60.0,
        max_entries: int = 1000,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")
        self.window_seconds = float(window_seconds)
        self.max_entries = int(max_entries)
        self._clock = clock or time.monotonic
        self._entries: "OrderedDict[str, float]" = OrderedDict()
        self._lock = RLock()
        self.duplicates = 0

    def __len__(self) -> int:
        with self._lock:
            self._expire(self._clock())
            return len(self._entries)

    def _expire(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._entries:
            key, seen_at = next(iter(self._entries.items()))
            if seen_at >= cutoff:
                break
            self._entries.popitem(last=False)

    def seen(self, key: str) -> bool:
        """Return True when the key was already seen inside the window."""
        now = self._clock()
        with self._lock:
            self._expire(now)
            if key in self._entries:
                self.duplicates += 1
                return True
            self._entries[key] = now
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return False

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.duplicates = 0
