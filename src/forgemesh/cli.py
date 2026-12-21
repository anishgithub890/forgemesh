import argparse
import json
import platform
import sys
from dataclasses import asdict

from forgemesh.application.ask import AskService
from forgemesh.config import APPROVED_MODELS, Settings
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaClient


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="forgemesh",
        description="ForgeMesh Local AI Engineering Agent",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    ask_parser = subparsers.add_parser("ask", help="Ask the local Qwen model")
    ask_parser.add_argument("prompt")
    ask_parser.add_argument("--json", action="store_true")

    doctor_parser = subparsers.add_parser(
        "doctor", help="Check local Ollama and model availability"
    )
    for command_parser in (ask_parser, doctor_parser):
        command_parser.add_argument("--model", choices=sorted(APPROVED_MODELS))

    args = parser.parse_args()

    try:
        settings = Settings.from_env(
            model_override=args.model,
        )

        client = OllamaClient(settings=settings)
        if args.command == "doctor":
            print(f"Platform: {platform.system()} {platform.machine()}")
            print(f"Model: {settings.model}")
            print(f"Socket timeout: {settings.timeout}s")
            print(f"Context size: {settings.context_size} tokens")
            print(f"Output limit: {settings.max_output_tokens} tokens")
            client.check_model()
            print("Ollama is reachable and the configured model is listed.")
            return 0

        result = AskService(client).ask(args.prompt)

    except ValueError as error:
        print(
            f"Invalid input or configuration: {error}",
            file=sys.stderr,
        )
        return 2

    except InferenceError as error:
        print(f"ForgeMesh inference failed: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(
            {
                **asdict(result),
                "complete": result.complete,
            },
            indent=2,
            ensure_ascii=False,
        ))
    else:
        print(result.content)
        print("\n--- Inference metrics ---")
        print(f"Model: {result.model}")
        print(f"Input tokens: {result.input_tokens}")
        print(f"Output tokens: {result.output_tokens}")
        print(f"Latency: {result.duration_seconds}s")

    if not result.complete:
        print("Warning: Incomplete generation.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
