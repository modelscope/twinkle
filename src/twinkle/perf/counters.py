# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator


class CounterRegistry:
    """Always-live monotonic counters: strictly additive, never reset, process-local.

    A name nobody has fed reads as ``0.0``; read window deltas via ``snapshot`` diffs.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, float] = {}

    def add(self, name: str, value: float) -> None:
        """Accumulate ``value`` into ``name`` -- the one mutation primitive."""
        with self._lock:
            self._values[name] = self._values.get(name, 0.0) + value

    def get(self, name: str) -> float:
        """Current total of ``name``; a never-fed name reads as ``0.0``."""
        with self._lock:
            return self._values.get(name, 0.0)

    def snapshot(self) -> dict[str, float]:
        """A copy of all current totals, for window-delta reads."""
        with self._lock:
            return dict(self._values)

    @contextmanager
    def time_span(self, name: str) -> Iterator[None]:
        """Accumulate wall time into ``name``; exception paths still count."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)


#: Process-level default; unlike the recorder it carries no enable gate (always live).
default_counters = CounterRegistry()
