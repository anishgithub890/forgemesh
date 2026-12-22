"""Atomic token reservations for an in-process gateway."""

from collections.abc import Callable
from math import isfinite
from threading import Lock
from time import monotonic

from forgemesh.inference.errors import RateLimitExceeded


class TokenBucket:
    def __init__(
        self,
        capacity: int,
        refill_per_second: float,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Token capacity must be a positive integer.")
        if not isfinite(refill_per_second) or refill_per_second < 0:
            raise ValueError("Token refill rate must be finite and nonnegative.")
        self._capacity = capacity
        self._rate = refill_per_second
        self._clock = clock
        self._last = clock()
        self._balance: float = capacity
        self._lock = Lock()

    @property
    def available_tokens(self) -> float:
        with self._lock:
            self._refill()
            return max(0, self._balance)

    def reserve(self, tokens: int) -> Callable[[int], None]:
        """Debit an estimate and return a one-time settlement callable."""
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Token reservations must be positive integers.")
        with self._lock:
            now = self._refill()
            if tokens > self._balance:
                retry = None
                if self._rate > 0 and tokens <= self._capacity:
                    retry = max(0, self._last - now) + (tokens - self._balance) / self._rate
                raise RateLimitExceeded(tokens, max(0, self._balance), retry)
            self._balance -= tokens

        settled = False

        def settle(actual_tokens: int) -> None:
            nonlocal settled
            if type(actual_tokens) is not int or actual_tokens < 0:
                raise ValueError("Actual token usage must be a nonnegative integer.")
            with self._lock:
                if settled:
                    raise ValueError("Token reservation has already been settled.")
                self._refill()
                self._balance = min(self._capacity, self._balance + tokens - actual_tokens)
                settled = True

        return settle

    def _refill(self) -> float:
        now = self._clock()
        if now > self._last:
            self._balance = min(self._capacity, self._balance + (now - self._last) * self._rate)
            self._last = now
        return now
