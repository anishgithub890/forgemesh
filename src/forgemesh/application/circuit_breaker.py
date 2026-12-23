"""Process-local circuit state for each runtime and model."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import monotonic

from forgemesh.application.retry import is_transient_failure
from forgemesh.inference.errors import CircuitOpenError


@dataclass
class _Circuit:
    failures: int = 0
    retry_at: float | None = None
    probing: bool = False


class CircuitBreaker:
    def __init__(
        self, *, failure_threshold: int = 3, cooldown_seconds: float = 30,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(failure_threshold) is not int or failure_threshold < 1:
            raise ValueError("Circuit failure threshold must be a positive integer.")
        if not isfinite(cooldown_seconds) or cooldown_seconds <= 0:
            raise ValueError("Circuit cooldown must be positive and finite.")
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._lock = Lock()
        self._circuits: dict[tuple[str, str], _Circuit] = {}

    @contextmanager
    def protect(self, runtime: str, model: str) -> Iterator[None]:
        key = (runtime, model)
        with self._lock:
            circuit = self._circuits.setdefault(key, _Circuit())
            if circuit.probing:
                raise CircuitOpenError(runtime, model, None)
            if circuit.retry_at is not None:
                remaining = circuit.retry_at - self._clock()
                if remaining > 0:
                    raise CircuitOpenError(runtime, model, remaining)
                circuit.probing = True
        try:
            yield
        except BaseException as error:
            self._finish(key, circuit, error)
            raise
        else:
            self._finish(key, circuit, None)

    def _finish(self, key: tuple[str, str], circuit: _Circuit, error: BaseException | None) -> None:
        with self._lock:
            # Replacing a circuit on transitions invalidates older in-flight attempts.
            if self._circuits.get(key) is not circuit:
                return
            if error is None:
                if circuit.probing:
                    del self._circuits[key]
                else:
                    circuit.failures = 0
                return
            transient = is_transient_failure(error)
            circuit.failures += int(transient)
            if transient and (circuit.probing or circuit.failures >= self._threshold):
                self._circuits[key] = _Circuit(retry_at=self._clock() + self._cooldown)
            elif circuit.probing:
                # An inconclusive probe (for example, consumer cancellation) can be tried again.
                circuit.probing = False
