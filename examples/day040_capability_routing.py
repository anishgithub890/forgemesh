"""Exercise context and schema checks against a pinned fixture registry."""

import argparse
import json
from time import perf_counter

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StructuredMessage
from forgemesh.inference.errors import NoRouteError
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.runtime import RuntimeMetadata


class SchemaFixture(FixtureRuntime):
    metadata = RuntimeMetadata("schema-fixture", frozenset({"buffered", "response_schema"}))

    def generate(self, prompt, *, settings, schema=None):
        if schema is None:
            return super().generate(prompt, settings=settings)
        self.dispatches += 1
        content = json.dumps({"action": {"type": "finish", "summary": "Hello."}})
        return Generation(settings.model, content, None, None, 0.0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("schema", "small-context", "no-route"), default="schema")
    args = parser.parse_args()
    registry = load_model_registry()
    preferred = registry.require("qwen3:4b-instruct")
    fallback = registry.require("qwen3:4b")
    if args.case == "schema":
        preferred = preferred.model_copy(update={"capabilities": frozenset({"buffered"})})
        candidates = (preferred, fallback)
        request = GenerationRequest(
            "Return a finish action.", task_kind=TaskKind.CHAT, response_schema=StructuredMessage.model_json_schema(),
        )
    else:
        fallback = fallback.model_copy(update={"context_limit": 1024})
        candidates = (fallback,) if args.case == "no-route" else (preferred, fallback)
        request = GenerationRequest("é" * (369 if args.case == "no-route" else 368), task_kind=TaskKind.CODE)

    registry = registry.model_copy(update={"models": candidates})
    inventory = {"models": [
        {"name": manifest.alias, "digest": manifest.digest, "details": {"quantization_level": manifest.quantization}}
        for manifest in candidates
    ]}
    runtime = SchemaFixture()
    gateway = Gateway(Settings(), runtime=runtime, router=RuleBasedRouter(registry, lambda: inventory))
    started = perf_counter()
    try:
        result = gateway.generate(request)
    except NoRouteError as error:
        if args.case != "no-route":
            raise
        print(json.dumps({"status": "no_route", "dispatches": runtime.dispatches, "reason": str(error)}, indent=2))
        return 0
    print(json.dumps({
        "status": "generated", "model": result.model, "dispatches": runtime.dispatches,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }, indent=2))
    return 1 if args.case == "no-route" else 0


if __name__ == "__main__":
    raise SystemExit(main())
