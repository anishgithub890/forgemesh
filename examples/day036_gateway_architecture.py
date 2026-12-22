"""Exercise the in-process gateway with a fixture or local Ollama."""

import argparse
import json
import sys

from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.config import OLLAMA_ENDPOINT, Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaClient


class FixtureClient:
    def __init__(self, *, settings: Settings):
        self.settings = settings

    def generate(self, prompt: str) -> Generation:
        return Generation(self.settings.model, "The local gateway is ready.", 8, 6, 0.001, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Use the configured local Ollama model")
    mode.add_argument("--deny", choices=("remote-endpoint", "remote-model"), help="Verify a policy rejection")
    args = parser.parse_args()

    endpoint = "https://example.invalid" if args.deny == "remote-endpoint" else OLLAMA_ENDPOINT
    model_alias = "qwen3:cloud" if args.deny == "remote-model" else None
    request = GenerationRequest("Say hello in one short sentence.", model_alias, endpoint)
    try:
        settings = Settings.from_env() if args.live else Settings()
        gateway = Gateway(settings, OllamaClient if args.live else FixtureClient)
        result = gateway.generate(request)
    except ValueError as error:
        if args.deny:
            print(json.dumps({"status": "denied", "scenario": args.deny, "reason": str(error)}, indent=2))
            return 0
        print(error, file=sys.stderr)
        return 2
    except InferenceError as error:
        print(error, file=sys.stderr)
        return 1
    if args.deny:
        print("Gateway accepted a request that should have been denied.", file=sys.stderr)
        return 1
    print(json.dumps({"status": "generated", "result": result.json_payload()}, indent=2))
    return 0 if result.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
