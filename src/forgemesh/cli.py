import argparse
import json
import sys
from dataclasses import asdict

from forgemesh.application.ask import AskService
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

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask the local AI model a question",
    )

    ask_parser.add_argument("prompt")

    ask_parser.add_argument(
        "--model",
        choices=[
            "qwen3:4b-instruct",
            "qwen3:4b",
            "qwen3:4b-thinking",
        ],
        default="qwen3:4b-instruct",
    )

    ask_parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        client = OllamaClient(model=args.model)
        service = AskService(client)
        result = service.ask(args.prompt)

    except (ValueError, RuntimeError, OSError):
        print("ForgeMesh inference failed.", file=sys.stderr)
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
