"""Demonstrate local stream fallback, cooldown, and recovery without Ollama."""

import argparse
import json
from time import perf_counter

from examples.day042_rate_limiting import Clock
from forgemesh.application.circuit_breaker import CircuitBreaker
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StreamComplete, StreamFailure
from forgemesh.inference.errors import InferenceServerError, NoRouteError
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.runtime import RuntimeMetadata


PRIMARY = "qwen3:4b-instruct"
FALLBACK = "qwen3:4b"


class CircuitFixture:
    metadata = RuntimeMetadata("circuit-fixture", frozenset({"buffered", "stream"}))

    def __init__(self):
        self.primary_down = True
        self.fail_after_text = False
        self.dispatches: list[str] = []

    def generate(self, prompt, *, settings, schema=None):
        self.dispatches.append(settings.model)
        if settings.model == PRIMARY and self.primary_down:
            raise InferenceServerError("Fixture primary is unavailable.", status=503)
        return Generation(settings.model, "Hello.", 4, 2, 0.0, "stop")

    def stream(self, prompt, *, settings, schema=None):
        if self.fail_after_text:
            yield "Partial text."
        result = self.generate(prompt, settings=settings, schema=schema)
        yield result.content
        yield result


def fixture_gateway(runtime, breaker, *, compatible=True):
    registry = load_model_registry()
    if not compatible:
        registry = registry.model_copy(update={
            "models": tuple(
                model.model_copy(update={"capabilities": frozenset({"buffered"})})
                if model.alias == FALLBACK else model
                for model in registry.models
            ),
        })
    inventory = {"models": [
        {"name": model.alias, "digest": model.digest, "details": {"quantization_level": model.quantization}}
        for model in registry.models
    ]}
    return Gateway(
        Settings(), runtime=runtime, circuit_breaker=breaker,
        router=RuleBasedRouter(registry, lambda: inventory),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("recovery", "incompatible"), default="recovery")
    args = parser.parse_args()
    clock = Clock()
    runtime = CircuitFixture()
    gateway = fixture_gateway(
        runtime, CircuitBreaker(failure_threshold=2, cooldown_seconds=5, clock=clock),
        compatible=args.case == "recovery",
    )
    request = GenerationRequest("Say hello.", task_kind=TaskKind.CHAT)
    started = perf_counter()
    failures = [list(gateway.stream(request))[-1] for _ in range(2)]
    assert all(isinstance(event, StreamFailure) and isinstance(event.error, InferenceServerError) for event in failures)
    terminal = list(gateway.stream(request))[-1]
    if args.case == "recovery":
        assert isinstance(terminal, StreamComplete) and terminal.generation.model == FALLBACK
        outcome = terminal.generation.model
    else:
        assert isinstance(terminal, StreamFailure) and isinstance(terminal.error, NoRouteError)
        outcome = str(terminal.error)
    clock.now += 5
    runtime.primary_down = False
    probe = list(gateway.stream(request))[-1]
    assert isinstance(probe, StreamComplete) and probe.generation.model == PRIMARY
    print(json.dumps({
        "failures_before_open": len(failures), "during_cooldown": outcome,
        "probe_model": probe.generation.model, "dispatches": runtime.dispatches,
        "fixture_elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
