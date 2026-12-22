"""Exercise rate limits, concurrent reservations, and clock rollback."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.rate_limit import TokenBucket
from forgemesh.config import Settings
from forgemesh.inference.errors import RateLimitExceeded


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class MeasuredFixture(FixtureRuntime):
    def generate(self, prompt, *, settings, schema=None):
        return replace(super().generate(prompt, settings=settings, schema=schema), input_tokens=12, output_tokens=5)


def gateway_report() -> dict:
    clock = Clock()
    bucket = TokenBucket(64, 10, clock=clock)
    runtime = MeasuredFixture()
    gateway = Gateway(Settings(max_output_tokens=16), runtime=runtime, token_bucket=bucket)
    request = GenerationRequest("Hello")
    gateway.generate(request)
    try:
        gateway.generate(request)
    except RateLimitExceeded as error:
        denied = {"requested_tokens": error.requested_tokens, "available_tokens": error.available_tokens,
                  "retry_after_seconds": error.retry_after_seconds, "dispatches": runtime.dispatches}
    else:
        raise RuntimeError("The second request should have been denied.")
    clock.now += 1
    gateway.generate(request)
    return {"status": "refilled", "denied": denied, "dispatches": runtime.dispatches,
            "available_tokens": bucket.available_tokens}


def concurrent_report() -> dict:
    bucket = TokenBucket(10, 0, clock=Clock())
    start = Barrier(8)

    def reserve(_):
        start.wait(timeout=5)
        try:
            bucket.reserve(3)
        except RateLimitExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as workers:
        accepted = sum(workers.map(reserve, range(8)))
    return {"accepted": accepted, "denied": 8 - accepted, "available_tokens": bucket.available_tokens}


def rollback_report() -> dict:
    clock = Clock()
    clock.now = 10
    bucket = TokenBucket(10, 2, clock=clock)
    bucket.reserve(10)
    balances = []
    for time in (8, 10, 11):
        clock.now = time
        balances.append(bucket.available_tokens)
    return {"times": [8, 10, 11], "available_tokens": balances}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("gateway", "concurrent", "rollback"), default="gateway")
    args = parser.parse_args()
    report = {"gateway": gateway_report, "concurrent": concurrent_report, "rollback": rollback_report}[args.case]()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
