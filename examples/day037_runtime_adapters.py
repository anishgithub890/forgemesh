"""Exercise a text-only fixture runtime and local Ollama through one gateway."""

import argparse
import json
import sys
from collections.abc import Callable

from forgemesh.application.ask import parse_structured_generation, structured_prompt
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StructuredMessage
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    UnsupportedRuntimeCapabilityError,
)
from forgemesh.inference.ollama import OllamaRuntimeAdapter
from forgemesh.inference.runtime import RuntimeMetadata


def fixture_response(prompt: str) -> str:
    return "Hello from the fixture runtime."


def fixture_timeout(prompt: str) -> str:
    raise TimeoutError("Fixture runtime timeout")


class FixtureRuntime:
    metadata = RuntimeMetadata("fixture", frozenset({"buffered"}))

    def __init__(self, backend: Callable[[str], str] = fixture_response):
        self._backend = backend
        self.dispatches = 0

    def generate(self, prompt: str, *, settings: Settings, schema: dict | None = None) -> Generation:
        if schema is not None:
            raise UnsupportedRuntimeCapabilityError("The fixture runtime cannot enforce a response schema.")
        self.dispatches += 1
        try:
            content = self._backend(prompt)
        except TimeoutError as error:
            raise InferenceTimeoutError("The fixture runtime timed out.") from error
        except ConnectionError as error:
            raise InferenceConnectionError("The fixture runtime connection failed.") from error
        if not isinstance(content, str) or not content.strip():
            raise InvalidInferenceResponseError("The fixture runtime returned no text.")
        return Generation(settings.model, content, None, None, 0.0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Use local Ollama")
    mode.add_argument("--simulate-timeout", action="store_true", help="Raise a fixture backend timeout")
    parser.add_argument("--tool-schema", action="store_true", help="Request the structured tool-action response schema")
    args = parser.parse_args()
    if args.simulate_timeout and args.tool_schema:
        parser.error("--simulate-timeout requires a buffered text request")
    fixture = FixtureRuntime(fixture_timeout if args.simulate_timeout else fixture_response)
    gateway = Gateway(Settings.from_env() if args.live else Settings(),
                      runtime=OllamaRuntimeAdapter() if args.live else fixture)
    prompt = "Say hello in one short sentence."
    schema = None
    if args.tool_schema:
        prompt = structured_prompt(
            'Return exactly this JSON object with no extra text: {"action":{"type":"finish","summary":"Hello."}}'
        )
        schema = StructuredMessage.model_json_schema()
    report = {"runtime": gateway.runtime_metadata.name, "capabilities": sorted(gateway.runtime_metadata.capabilities)}
    try:
        result = gateway.generate(GenerationRequest(prompt, response_schema=schema))
        if not result.complete:
            print("Runtime generation did not finish.", file=sys.stderr)
            return 1
        report.update(status="generated", result=result.json_payload())
        if args.tool_schema:
            report["action"] = parse_structured_generation(result).model_dump()
    except UnsupportedRuntimeCapabilityError as error:
        if args.live or not args.tool_schema:
            print(error, file=sys.stderr)
            return 1
        report.update(status="denied", error=type(error).__name__)
    except InferenceError as error:
        if not args.simulate_timeout or not isinstance(error, InferenceTimeoutError):
            print(error, file=sys.stderr)
            return 1
        report.update(status="timeout", error=type(error).__name__)
    if not args.live:
        report["dispatches"] = fixture.dispatches
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
