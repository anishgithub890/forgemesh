import argparse
import asyncio
import json
import platform
import sys
import time
from collections.abc import Generator
from contextlib import closing
from dataclasses import asdict

from forgemesh.application.ask import AskService, ask_async, ask_structured, stream_ask
from forgemesh.config import APPROVED_MODELS, Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError
from forgemesh.inference.ollama import AsyncOllamaClient, OllamaClient


def _print_stream(
    events: Generator[str | Generation, None, None],
) -> tuple[Generation, float | None]:
    start = time.perf_counter()
    first_text_seconds = None
    try:
        with closing(events):
            for event in events:
                if isinstance(event, Generation):
                    return event, first_text_seconds
                if first_text_seconds is None:
                    first_text_seconds = time.perf_counter() - start
                print(event, end="", flush=True)
    finally:
        if first_text_seconds is not None:
            print(flush=True)
    raise InvalidInferenceResponseError("Stream ended without a final generation result.")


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
    ask_parser.add_argument(
        "--async", dest="async_mode", action="store_true", help="Use async HTTP for buffered answers"
    )
    output_formats = ask_parser.add_mutually_exclusive_group()
    output_formats.add_argument("--json", action="store_true")
    output_formats.add_argument("--stream", action="store_true", help="Display text as it arrives")
    output_formats.add_argument("--structured", action="store_true", help="Return a validated action")

    doctor_parser = subparsers.add_parser(
        "doctor", help="Check local Ollama and model availability"
    )
    for command_parser in (ask_parser, doctor_parser):
        command_parser.add_argument("--model", choices=sorted(APPROVED_MODELS))

    args = parser.parse_args()
    if args.command == "ask" and args.async_mode and (args.stream or args.structured):
        ask_parser.error("--async supports text and --json output only")
    first_text_seconds = None

    try:
        settings = Settings.from_env(
            model_override=args.model,
        )

        if args.command == "doctor":
            print(f"Platform: {platform.system()} {platform.machine()}")
            print(f"Model: {settings.model}")
            print(f"Socket timeout: {settings.timeout}s")
            print(f"Context size: {settings.context_size} tokens")
            print(f"Output limit: {settings.max_output_tokens} tokens")
            OllamaClient(settings=settings).check_model()
            print("Ollama is reachable and the configured model is listed.")
            return 0

        if args.async_mode:
            result = asyncio.run(ask_async(AsyncOllamaClient(settings), args.prompt))
        else:
            client = OllamaClient(settings=settings)
            if args.structured:
                message = ask_structured(client, args.prompt)
                print(message.model_dump_json(indent=2))
                return 0
            if args.stream:
                result, first_text_seconds = _print_stream(stream_ask(client, args.prompt))
            else:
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

    except KeyboardInterrupt:
        print("ForgeMesh interrupted.", file=sys.stderr)
        return 130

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
        if not args.stream:
            print(result.content)
        print("\n--- Inference metrics ---")
        print(f"Model: {result.model}")
        print(f"Input tokens: {result.input_tokens}")
        print(f"Output tokens: {result.output_tokens}")
        print(f"Latency: {result.duration_seconds}s")
        if first_text_seconds is not None:
            print(f"Time to first text: {first_text_seconds:.3f}s")

    if not result.complete:
        print("Warning: Incomplete generation.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
