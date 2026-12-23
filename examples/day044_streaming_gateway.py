"""Inspect typed streaming events and connection cleanup with an offline fixture."""

import argparse
import json
from contextlib import closing
from time import perf_counter

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StreamComplete, StreamFailure, StreamText
from forgemesh.inference.errors import InferenceConnectionError
from forgemesh.inference.runtime import RuntimeMetadata


class StreamingFixture(FixtureRuntime):
    metadata = RuntimeMetadata("streaming-fixture", frozenset({"buffered", "stream"}))

    def __init__(self, *, fail=False):
        super().__init__()
        self.fail = fail
        self.closed = False

    def stream(self, prompt, *, settings, schema=None):
        self.dispatches += 1
        try:
            yield "Hello"
            if self.fail:
                raise InferenceConnectionError("Fixture connection closed after the first chunk.")
            yield " world"
            yield Generation(settings.model, "Hello world", 4, 2, 0.0, "stop")
        finally:
            self.closed = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("complete", "failure", "disconnect"), default="complete")
    args = parser.parse_args()
    runtime = StreamingFixture(fail=args.case == "failure")
    gateway = Gateway(Settings(), runtime=runtime)
    output = []
    started = perf_counter()
    first_text_ms = None
    with closing(gateway.stream(GenerationRequest("Say hello."))) as events:
        for event in events:
            if isinstance(event, StreamText):
                if first_text_ms is None:
                    first_text_ms = (perf_counter() - started) * 1000
                output.append({"type": "text", "text": event.text})
                if args.case == "disconnect":
                    break
            elif isinstance(event, StreamComplete):
                output.append({"type": "complete", "model": event.generation.model})
            elif isinstance(event, StreamFailure):
                output.append({"type": "error", "error": type(event.error).__name__, "partial": event.partial})
    print(json.dumps({
        "events": output, "first_text_ms": first_text_ms, "connection_closed": runtime.closed,
        "dispatches": runtime.dispatches,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
