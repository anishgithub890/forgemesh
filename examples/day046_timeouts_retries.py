"""Verify bounded retries, deadline exhaustion, and partial stream behavior."""

import argparse
import json

from examples.day037_runtime_adapters import FixtureRuntime
from examples.day042_rate_limiting import Clock
from examples.day044_streaming_gateway import StreamingFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.retry import RetryPolicy
from forgemesh.config import Settings
from forgemesh.inference.contracts import StreamFailure
from forgemesh.inference.errors import InferenceConnectionError, InferenceError, InferenceServerError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("retry", "permanent", "deadline", "partial"), default="retry")
    args = parser.parse_args()
    clock = Clock()
    delays = []
    failures = 0

    def pause(delay):
        delays.append(delay)
        clock.now += delay

    def backend(prompt):
        nonlocal failures
        failures += 1
        if args.case == "permanent":
            raise InferenceServerError("Fixture rejected the request.", status=400)
        if failures == 1:
            raise InferenceConnectionError("Fixture connection failed.")
        return "The retry completed."

    runtime = StreamingFixture(fail=True) if args.case == "partial" else FixtureRuntime(backend)
    policy = RetryPolicy(clock=clock, pause=pause, jitter=lambda low, high: high)
    gateway = Gateway(Settings(), runtime=runtime, retry_policy=policy)
    request = GenerationRequest("Say hello.", deadline_seconds=0.01 if args.case == "deadline" else 1)
    try:
        if args.case == "partial":
            *chunks, terminal = gateway.stream(request)
            assert isinstance(terminal, StreamFailure)
            report = {"status": "partial", "text": "".join(chunk.text for chunk in chunks),
                      "error": type(terminal.error).__name__}
        else:
            report = {"status": "completed" if gateway.generate(request).complete else "incomplete"}
    except InferenceError as error:
        report = {"status": "failed", "error": type(error).__name__}
    print(json.dumps({**report, "attempts": runtime.dispatches, "backoffs": delays}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
