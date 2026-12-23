"""Bounded FIFO admission for buffered inference on one event loop."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import isfinite

from forgemesh.inference.errors import QueueDeadlineExceeded, QueueSaturated


class AsyncInferenceQueue:
    """Run one request at a time with a separate limit on waiting requests."""

    def __init__(self, *, max_waiting: int) -> None:
        if type(max_waiting) is not int or max_waiting < 0:
            raise ValueError("The waiting limit must be a nonnegative integer.")
        self._max_waiting = max_waiting
        self._waiting: deque[asyncio.Future[None]] = deque()
        self._active = False
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @asynccontextmanager
    async def slot(self, *, timeout_seconds: float | None = None) -> AsyncIterator[float]:
        """Yield the queue wait in seconds when admitted."""
        if timeout_seconds is not None and (not isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("Queue timeout must be positive and finite.")
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("An inference queue belongs to one event loop.")

        started = loop.time()
        if self._active or self._waiting:
            if len(self._waiting) >= self._max_waiting:
                raise QueueSaturated("The async inference queue is full.")
            ticket = loop.create_future()
            self._waiting.append(ticket)
            deadline = None if timeout_seconds is None else started + timeout_seconds
            try:
                async with asyncio.timeout_at(deadline):
                    await ticket
                if deadline is not None and loop.time() >= deadline:
                    raise TimeoutError
                self._active = True
            except TimeoutError:
                raise QueueDeadlineExceeded("Inference queue deadline expired before dispatch.") from None
            finally:
                self._waiting.remove(ticket)
                self._wake_next()
        else:
            self._active = True

        try:
            yield loop.time() - started
        finally:
            self._active = False
            self._wake_next()

    def _wake_next(self) -> None:
        if not self._active and self._waiting and not self._waiting[0].done():
            self._waiting[0].set_result(None)
