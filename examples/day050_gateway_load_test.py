"""Measure the local buffered gateway with a timed mock runtime."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from threading import Lock, local
from time import monotonic, sleep

from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import QueueSaturated
from forgemesh.inference.runtime import RuntimeMetadata


P95_OVERHEAD_BUDGET_MS = 100
REQUEST = GenerationRequest("Say hello.")


class MeasuredScheduler(SingleConcurrencyScheduler):
    def __init__(self, *, max_waiting: int):
        super().__init__(max_waiting=max_waiting)
        self.timings = local()

    @contextmanager
    def slot(self, *, timeout_seconds=None):
        with super().slot(timeout_seconds=timeout_seconds) as waited:
            self.timings.wait_seconds = waited
            yield waited


class TimedRuntime:
    metadata = RuntimeMetadata("load-fixture", frozenset({"buffered"}))

    def __init__(self, latency_seconds: float):
        self.latency_seconds = latency_seconds
        self.dispatches = 0
        self.peak_in_flight = 0
        self._active = 0
        self._lock = Lock()

    def generate(self, prompt, *, settings, schema=None):
        started = monotonic()
        with self._lock:
            self.dispatches += 1
            self._active += 1
            self.peak_in_flight = max(self._active, self.peak_in_flight)
        try:
            sleep(self.latency_seconds)
        finally:
            with self._lock:
                self._active -= 1
        return Generation(settings.model, "Hello.", 4, 2, monotonic() - started, "stop")


@dataclass(frozen=True)
class Timing:
    end_to_end: float
    queue_wait: float
    inference: float

    @property
    def overhead(self) -> float:
        return self.end_to_end - self.queue_wait - self.inference


def p95_ms(seconds: list[float]) -> float | None:
    if not seconds:
        return None
    rank = (95 * len(seconds) + 99) // 100
    return sorted(seconds)[rank - 1] * 1000


def measure_load(concurrency: int, requests: int, max_waiting: int, latency_seconds: float) -> dict:
    scheduler = MeasuredScheduler(max_waiting=max_waiting)
    runtime = TimedRuntime(latency_seconds)
    gateway = Gateway(Settings(), runtime=runtime, scheduler=scheduler)

    def run_request(_: int) -> Timing | None:
        started = monotonic()
        try:
            result = gateway.generate(REQUEST)
        except QueueSaturated:
            return None
        elapsed = monotonic() - started
        if not result.complete:
            raise RuntimeError("The load fixture returned an incomplete response.")
        return Timing(elapsed, scheduler.timings.wait_seconds, result.duration_seconds)

    timings = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        started = monotonic()
        for offset in range(0, requests, concurrency):
            burst = range(offset, min(offset + concurrency, requests))
            timings.extend(timing for timing in pool.map(run_request, burst) if timing is not None)
        elapsed = monotonic() - started
    return {
        "concurrency": concurrency,
        "requests": requests,
        "completed": len(timings),
        "saturated": requests - len(timings),
        "dispatches": runtime.dispatches,
        "peak_in_flight": runtime.peak_in_flight,
        "waiting_after": scheduler.waiting_count,
        "elapsed_seconds": elapsed,
        "completed_per_second": len(timings) / elapsed,
        "end_to_end_p95_ms": p95_ms([timing.end_to_end for timing in timings]),
        "queue_wait_p95_ms": p95_ms([timing.queue_wait for timing in timings]),
        "inference_p95_ms": p95_ms([timing.inference for timing in timings]),
        "gateway_overhead_p95_ms": p95_ms([timing.overhead for timing in timings]),
    }


def verify_saturation(max_waiting: int, *, overflow_requests: int = 32) -> dict:
    scheduler = SingleConcurrencyScheduler(max_waiting=max_waiting)
    runtime = TimedRuntime(0)
    gateway = Gateway(Settings(), runtime=runtime, scheduler=scheduler)
    rejected = 0
    with ThreadPoolExecutor(max_workers=max(1, max_waiting)) as pool:
        with scheduler.slot():
            waiting = [pool.submit(gateway.generate, REQUEST) for _ in range(max_waiting)]
            deadline = monotonic() + 3
            while scheduler.waiting_count < max_waiting:
                if monotonic() >= deadline:
                    raise RuntimeError("The overload fixture did not fill the waiting queue.")
                sleep(0.001)
            peak_waiting = scheduler.waiting_count
            for _ in range(overflow_requests):
                try:
                    gateway.generate(GenerationRequest(REQUEST.prompt, queue_timeout_seconds=0.05))
                except QueueSaturated:
                    rejected += 1
                peak_waiting = max(peak_waiting, scheduler.waiting_count)
            dispatches_while_full = runtime.dispatches
        if not all(future.result().complete for future in waiting):
            raise RuntimeError("The overload fixture did not drain successfully.")
    recovered = gateway.generate(REQUEST).complete
    return {
        "waiting_limit": max_waiting,
        "peak_waiting": peak_waiting,
        "overflow_requests": overflow_requests,
        "queue_saturated": rejected,
        "dispatches_while_full": dispatches_while_full,
        "dispatches_after_recovery": runtime.dispatches,
        "waiting_after": scheduler.waiting_count,
        "recovered": recovered,
    }


def passes_gate(rows: list[dict], overload: dict) -> bool:
    waiting_limit = overload["waiting_limit"]
    return all(
        row["completed"] == row["dispatches"] > 0
        and (row["concurrency"] > waiting_limit + 1 or row["saturated"] == 0)
        and row["peak_in_flight"] == 1
        and row["waiting_after"] == 0
        and row["gateway_overhead_p95_ms"] < P95_OVERHEAD_BUDGET_MS
        for row in rows
    ) and (
        overload["queue_saturated"] == overload["overflow_requests"]
        and overload["peak_waiting"] == waiting_limit
        and overload["dispatches_while_full"] == 0
        and overload["dispatches_after_recovery"] == waiting_limit + 1
        and overload["waiting_after"] == 0
        and overload["recovered"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=32, help="Requests per concurrency level")
    parser.add_argument("--max-waiting", type=int, default=3)
    parser.add_argument("--model-latency-ms", type=float, default=10)
    args = parser.parse_args()
    if args.requests < 1 or any(level < 1 or level > args.requests for level in args.concurrency):
        parser.error("Concurrency must be between one and the number of requests.")
    if args.max_waiting < 0 or not isfinite(args.model_latency_ms) or args.model_latency_ms < 0:
        parser.error("The waiting limit and model latency must be finite and nonnegative.")

    rows = [
        measure_load(level, args.requests, args.max_waiting, args.model_latency_ms / 1000)
        for level in args.concurrency
    ]
    overload = verify_saturation(args.max_waiting)
    passed = passes_gate(rows, overload)
    print(json.dumps({
        "mock_model_latency_ms": args.model_latency_ms,
        "gateway_overhead_p95_budget_ms": P95_OVERHEAD_BUDGET_MS,
        "mock_load_gate_passed": passed,
        "scenarios": rows,
        "overload": overload,
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
