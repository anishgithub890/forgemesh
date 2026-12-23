"""Show local gateway metrics from deterministic buffered and streamed inference."""

import argparse
import json
from contextlib import closing

from examples.day042_rate_limiting import Clock
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.metrics import GatewayMetrics
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceConnectionError
from forgemesh.inference.runtime import RuntimeMetadata


class MetricsFixture:
    metadata = RuntimeMetadata("metrics-fixture", frozenset({"buffered", "stream"}))

    def __init__(self, clock: Clock):
        self.clock = clock
        self.fail = False

    def generate(self, prompt, *, settings, schema=None):
        self.clock.now += 0.125
        return Generation(settings.model, "Hello.", 4, 2, 0.125, "stop")

    def stream(self, prompt, *, settings, schema=None):
        self.clock.now += 0.0625
        if self.fail:
            raise InferenceConnectionError("Fixture failed before text.")
        yield "Hello."
        self.clock.now += 0.125
        yield Generation(settings.model, "Hello.", 4, 2, 0.1875, "stop")


def percentile(series: dict, last_bound: float) -> str:
    upper = series["p95_upper_seconds"]
    if upper is not None:
        return f"≤{upper:g}"
    return f">{last_bound:g}" if series["samples"] else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the raw metrics snapshot")
    args = parser.parse_args()
    clock = Clock()
    runtime = MetricsFixture(clock)
    metrics = GatewayMetrics(clock=clock)
    gateway = Gateway(Settings(), runtime=runtime, metrics=metrics)
    request = GenerationRequest("Say hello.")
    gateway.generate(request)
    list(gateway.stream(GenerationRequest("Say hello.", model_alias="qwen3:4b")))
    with closing(gateway.stream(request)) as stream:
        next(stream)
    runtime.fail = True
    list(gateway.stream(request))

    snapshot = metrics.snapshot()
    if args.json:
        print(json.dumps(snapshot, indent=2))
        return 0

    widths = "{:<20} {:<10} {:>8} {:>15} {:>15} {:>14} {:>13}"
    print(widths.format("Model", "Outcome", "Attempts", "Inference P95 s", "Queue P95 s", "TTFT P95 s", "Output tokens"))
    last_bound = snapshot["bucket_upper_seconds"][-2]
    for row in snapshot["series"]:
        print(widths.format(
            row["model"], row["outcome"], row["inference_attempts"],
            percentile(row["inference_duration_seconds"], last_bound),
            percentile(row["queue_wait_seconds"], last_bound),
            percentile(row["inference_ttft_seconds"], last_bound),
            row["output_tokens"] if row["output_tokens"] is not None else "n/a",
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
