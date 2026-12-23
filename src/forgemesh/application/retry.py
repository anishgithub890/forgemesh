"""Bounded jittered retries for transient, pre-output inference failures."""

from collections.abc import Callable
from math import isfinite
from random import uniform
from time import monotonic, sleep

from forgemesh.inference.deadline import Deadline
from forgemesh.inference.errors import (
    InferenceConnectionError, InferenceError, InferenceServerError, InferenceTimeoutError,
    QueueDeadlineExceeded, RequestDeadlineExceeded,
)


TRANSIENT_STATUSES = frozenset({408, 429, 502, 503, 504})


def is_transient_failure(error: BaseException) -> bool:
    if isinstance(error, (QueueDeadlineExceeded, RequestDeadlineExceeded)):
        return False
    return (
        isinstance(error, (InferenceConnectionError, InferenceTimeoutError))
        or isinstance(error, InferenceServerError) and error.status in TRANSIENT_STATUSES
    )


class RetryPolicy:
    def __init__(
        self, *, max_attempts: int = 3, initial_backoff: float = 0.05, max_backoff: float = 0.5,
        clock: Callable[[], float] = monotonic, pause: Callable[[float], None] = sleep,
        jitter: Callable[[float, float], float] = uniform,
    ) -> None:
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("Maximum attempts must be a positive integer.")
        if not (isfinite(initial_backoff) and isfinite(max_backoff) and 0 < initial_backoff <= max_backoff):
            raise ValueError("Backoff limits must be finite, positive, and ordered.")
        self._max_attempts = max_attempts
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._clock = clock
        self._pause = pause
        self._jitter = jitter

    def deadline(self, seconds: float | None) -> Deadline | None:
        if seconds is None:
            return None
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("Request deadline must be positive and finite.")
        return Deadline(self._clock() + seconds, self._clock)

    def wait_to_retry(self, error: InferenceError, failures: int, deadline: Deadline | None) -> bool:
        if deadline is None or failures >= self._max_attempts or not is_transient_failure(error):
            return False
        cap = self._initial_backoff
        for _ in range(failures - 1):
            cap = min(cap * 2, self._max_backoff)
            if cap == self._max_backoff:
                break
        delay = self._jitter(0, cap)
        if delay >= deadline.remaining():
            raise RequestDeadlineExceeded("Inference request deadline leaves no time for another retry.") from error
        self._pause(delay)
        deadline.remaining()
        return True
