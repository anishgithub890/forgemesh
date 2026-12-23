"""Carry a monotonic request deadline through synchronous inference calls."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .errors import RequestDeadlineExceeded


@dataclass(frozen=True)
class Deadline:
    expires_at: float
    clock: Callable[[], float]

    def remaining(self) -> float:
        available = self.expires_at - self.clock()
        if available <= 0:
            raise RequestDeadlineExceeded("Inference request deadline expired.")
        return available


_current_deadline: ContextVar[Deadline | None] = ContextVar("inference_deadline", default=None)


@contextmanager
def use_deadline(deadline: Deadline | None) -> Iterator[None]:
    if deadline is None:
        yield
        return
    marker = _current_deadline.set(deadline)
    try:
        yield
    finally:
        _current_deadline.reset(marker)


def remaining_timeout(timeout: float | None = None) -> float | None:
    deadline = _current_deadline.get()
    if deadline is None:
        return timeout
    available = deadline.remaining()
    return available if timeout is None else min(timeout, available)
