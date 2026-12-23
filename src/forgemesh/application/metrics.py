"""Bounded, process-local metrics for admitted gateway inference attempts."""

from asyncio import CancelledError
from bisect import bisect_left
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from threading import Lock
from time import monotonic

from forgemesh.config import APPROVED_MODELS
from forgemesh.inference.contracts import Generation


_SECONDS_BOUNDS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 120.0, 300.0)


class _Outcome(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class _Histogram:
    buckets: list[int] = field(default_factory=lambda: [0] * (len(_SECONDS_BOUNDS) + 1))

    def observe(self, value: float | None) -> None:
        if value is not None and isfinite(value) and value >= 0:
            self.buckets[bisect_left(_SECONDS_BOUNDS, value)] += 1

    def snapshot(self) -> dict:
        count = sum(self.buckets)
        target = (95 * count + 99) // 100
        cumulative = 0
        p95 = None
        for index, upper in enumerate(_SECONDS_BOUNDS):
            cumulative += self.buckets[index]
            if count and cumulative >= target:
                p95 = upper
                break
        return {"samples": count, "p95_upper_seconds": p95, "buckets": self.buckets.copy()}


@dataclass
class _Series:
    attempts: int = 0
    duration: _Histogram = field(default_factory=_Histogram)
    queue_wait: _Histogram = field(default_factory=_Histogram)
    ttft: _Histogram = field(default_factory=_Histogram)
    output_tokens: int = 0
    output_token_samples: int = 0


@dataclass
class InferenceAttempt:
    clock: Callable[[], float]
    started: float
    ttft: float | None = None
    complete: bool = False
    output_tokens: int | None = None

    def first_text(self) -> None:
        if self.ttft is None:
            self.ttft = self.clock() - self.started

    def result(self, generation: Generation) -> None:
        self.complete = generation.complete
        self.output_tokens = generation.output_tokens


class GatewayMetrics:
    def __init__(self, *, clock: Callable[[], float] = monotonic):
        self._clock = clock
        self._lock = Lock()
        self._series: dict[tuple[str, _Outcome], _Series] = {}

    @contextmanager
    def measure(self, model: str, queue_wait_seconds: float) -> Iterator[InferenceAttempt | None]:
        # Cap label cardinality even if a caller bypasses validated gateway settings.
        if model not in APPROVED_MODELS:
            yield None
            return
        attempt = InferenceAttempt(self._clock, self._clock())
        try:
            yield attempt
        except (CancelledError, GeneratorExit, KeyboardInterrupt):
            outcome = _Outcome.CANCELLED
            raise
        except BaseException:
            outcome = _Outcome.ERROR
            raise
        else:
            outcome = _Outcome.COMPLETE if attempt.complete else _Outcome.INCOMPLETE
        finally:
            elapsed = self._clock() - attempt.started
            with self._lock:
                key = model, outcome
                if key not in self._series:
                    self._series[key] = _Series()
                series = self._series[key]
                series.attempts += 1
                series.duration.observe(elapsed)
                series.queue_wait.observe(queue_wait_seconds)
                series.ttft.observe(attempt.ttft)
                if type(attempt.output_tokens) is int and attempt.output_tokens >= 0:
                    series.output_tokens += attempt.output_tokens
                    series.output_token_samples += 1

    def snapshot(self) -> dict:
        """Return independent JSON-compatible rows and bucket bounds in seconds."""
        with self._lock:
            return {
                "bucket_upper_seconds": [*_SECONDS_BOUNDS, None],
                "series": [
                    {
                        "model": model,
                        "outcome": outcome.value,
                        "inference_attempts": series.attempts,
                        "inference_duration_seconds": series.duration.snapshot(),
                        "queue_wait_seconds": series.queue_wait.snapshot(),
                        "inference_ttft_seconds": series.ttft.snapshot(),
                        "output_tokens": series.output_tokens if series.output_token_samples else None,
                        "output_token_samples": series.output_token_samples,
                    }
                    for (model, outcome), series in sorted(self._series.items())
                ],
            }
