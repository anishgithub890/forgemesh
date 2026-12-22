"""Exercise deterministic routing with fixture inventory or local Ollama."""

import argparse
import json
import sys
from time import perf_counter

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import Settings
from forgemesh.inference.errors import InferenceError, NoRouteError
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.ollama import OllamaClient, OllamaRuntimeAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-kind", type=TaskKind, choices=tuple(TaskKind), default=TaskKind.CHAT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Use local Ollama for inventory and generation")
    mode.add_argument("--no-route", action="store_true", help="Exercise the typed denial with empty fixture inventory")
    args = parser.parse_args()
    fixture = FixtureRuntime()
    started = perf_counter()
    try:
        settings = Settings.from_env() if args.live else Settings()
        registry = load_model_registry()
        if args.live:
            inventory = OllamaClient(settings).model_inventory
            runtime = OllamaRuntimeAdapter()
        else:
            def inventory():
                return {"models": [] if args.no_route else [
                    {"name": model.alias, "digest": model.digest, "details": {"quantization_level": model.quantization}}
                    for model in registry.models
                ]}

            runtime = fixture
        gateway = Gateway(settings, runtime=runtime, router=RuleBasedRouter(registry, inventory))
        result = gateway.generate(GenerationRequest("Say hello in one short sentence.", task_kind=args.task_kind))
    except NoRouteError as error:
        if not args.no_route:
            print(error, file=sys.stderr)
            return 1
        print(json.dumps({"status": "no_route", "error": type(error).__name__, "dispatches": fixture.dispatches}, indent=2))
        return 0
    except (InferenceError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.no_route:
        print("The gateway unexpectedly dispatched without a ready model.", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": "generated" if result.complete else "incomplete",
        "task_kind": args.task_kind, "elapsed_seconds": round(perf_counter() - started, 3),
        "result": result.json_payload(),
    }, indent=2))
    return 0 if result.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
