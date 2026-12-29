"""Fixed-name numeric recall measurements shared by copied worker contexts."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import perf_counter
from typing import Iterator, Optional


class RecallTiming:
    def __init__(self) -> None:
        self.lock = Lock()
        self.work: Counter[str] = Counter()
        self.phases: Counter[str] = Counter()
        self.cursor = perf_counter()

    def checkpoint(self, phase: str) -> float:
        """Partition wall time on the request thread, including waits between yields."""
        now = perf_counter()
        self.phases[phase] += (now - self.cursor) * 1000
        self.cursor = now
        return now

    def observe(self, name: str, started: float) -> None:
        ms = (perf_counter() - started) * 1000
        with self.lock:
            self.work[name + "_count"] += 1
            self.work[name + "_ms"] += ms
            key = name + "_max_ms"
            self.work[key] = max(self.work[key], ms)

    def increment(self, key: str) -> None:
        with self.lock:
            self.work[key] += 1

    def fields(self) -> dict:
        return {
            "phase_ms": {k: round(v, 2) for k, v in self.phases.items()},
            "work": {k: round(v, 2) for k, v in self.work.items()},
        }


_current: ContextVar[Optional[RecallTiming]] = ContextVar("recall_timing", default=None)


@contextmanager
def collect() -> Iterator[None]:
    token = _current.set(RecallTiming())
    try:
        yield
    finally:
        _current.reset(token)


def current() -> RecallTiming:
    trace = _current.get()
    assert trace is not None
    return trace


@contextmanager
def measure(name: str) -> Iterator[None]:
    trace = _current.get()
    if trace is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        trace.observe(name, started)


def graph_failure(name: str, exc: Exception) -> None:
    trace = _current.get()
    if trace is None:
        return
    trace.increment(name + "_errors")
    # FalkorDB also reports query timeouts as Redis ResponseError.
    if (
        isinstance(exc, TimeoutError)
        or "timeout" in type(exc).__name__.lower()
        or any(marker in str(exc).lower() for marker in ("timed out", "timeout"))
    ):
        trace.increment(name + "_timeouts")


def active() -> Optional[RecallTiming]:
    return _current.get()
