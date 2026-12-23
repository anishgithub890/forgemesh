"""Verify scoped response reuse, expiry, and mutation bypass offline."""

import argparse
import json
from dataclasses import replace
from time import perf_counter

from examples.day037_runtime_adapters import FixtureRuntime
from examples.day042_rate_limiting import Clock
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.response_cache import CacheScope, ResponseCache
from forgemesh.config import Settings


class CacheFixture(FixtureRuntime):
    revision = "fixture-v1"

    def cache_model_revision(self, settings, schema):
        return self.revision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("hit", "expiry", "isolation"), default="hit")
    args = parser.parse_args()
    runtime = CacheFixture()
    clock = Clock()
    cache = ResponseCache(ttl_seconds=5, max_entries=16, clock=clock)
    gateway = Gateway(Settings(), runtime=runtime, response_cache=cache)
    scope = CacheScope("fixture-owner", "fixture-repo", "a" * 40)
    request = GenerationRequest("Say hello.", cache_scope=scope, cache_policy="read_only")
    hits = []
    elapsed = []

    def run(selected):
        started = perf_counter()
        result = gateway.generate(selected)
        elapsed.append(round((perf_counter() - started) * 1000, 3))
        hits.append(result.cache_hit)

    run(request)
    if args.case == "expiry":
        clock.now = 5
        run(request)
    elif args.case == "isolation":
        run(replace(request, cache_scope=replace(scope, owner_id="other-owner")))
        run(replace(request, cache_scope=replace(scope, commit="b" * 40)))
        run(replace(request, cache_policy="mutation"))
        run(replace(request, cache_policy="tool"))
        runtime.revision = "fixture-v2"
        run(request)
    run(request)
    print(json.dumps({"cache_hits": hits, "dispatches": runtime.dispatches, "elapsed_ms": elapsed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
