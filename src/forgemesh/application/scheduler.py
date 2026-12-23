"""FIFO admission for one in-process generation at a time."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite
from threading import TIMEOUT_MAX, Condition
from time import monotonic

from forgemesh.inference.errors import QueueDeadlineExceeded, QueueSaturated


class SingleConcurrencyScheduler:
    def __init__(self, *, max_waiting: int | None = None) -> None:
        if max_waiting is not None and (type(max_waiting) is not int or max_waiting < 0):
            raise ValueError("The waiting limit must be a nonnegative integer.")
        self._max_waiting = max_waiting
        self._condition = Condition()
        self._waiting: deque[object] = deque()
        self._active = False

    @property
    def waiting_count(self) -> int:
        with self._condition:
            return len(self._waiting)

    @contextmanager
    def slot(self, *, timeout_seconds: float | None = None) -> Iterator[float]:
        """Yield queue wait in seconds, or expire before admitting the request."""
        if timeout_seconds is not None and (not isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("Queue timeout must be positive and finite.")
        started = monotonic()
        deadline = None if timeout_seconds is None else started + timeout_seconds
        ticket = object()
        with self._condition:
            if (
                self._max_waiting is not None
                and (self._active or self._waiting)
                and len(self._waiting) >= self._max_waiting
            ):
                raise QueueSaturated("The synchronous inference queue is full.")
            self._waiting.append(ticket)
            try:
                while True:
                    now = monotonic()
                    remaining = None if deadline is None else deadline - now
                    if remaining is not None and remaining <= 0:
                        raise QueueDeadlineExceeded("Inference queue deadline expired before dispatch.")
                    if not self._active and self._waiting[0] is ticket:
                        break
                    self._condition.wait(None if remaining is None else min(remaining, TIMEOUT_MAX))
            except BaseException:
                self._waiting.remove(ticket)
                self._condition.notify_all()
                raise
            self._waiting.popleft()
            self._active = True
        try:
            yield now - started
        finally:
            with self._condition:
                self._active = False
                self._condition.notify_all()
