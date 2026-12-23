import asyncio
import json
import platform
import sys
import time
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from typing import Annotated

import typer

from forgemesh.application.ask import ask_async, parse_structured_generation, structured_prompt
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import APPROVED_MODELS, Settings
from forgemesh.inference.contracts import Generation, StreamComplete, StreamEvent, StreamFailure, StructuredMessage
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.ollama import AsyncOllamaClient, OllamaClient, OllamaRuntimeAdapter


app = typer.Typer(
    help="ForgeMesh Local AI Engineering Agent",
    add_completion=False,
    no_args_is_help=True,
)
ModelOption = Annotated[
    str | None,
    typer.Option("--model", help=f"Override the local model ({', '.join(sorted(APPROVED_MODELS))})"),
]


def _print_stream(
    events: Generator[StreamEvent, None, None],
) -> tuple[Generation, float | None]:
    start = time.perf_counter()
    first_text_seconds = None
    try:
        with closing(events):
            for event in events:
                if isinstance(event, StreamComplete):
                    return event.generation, first_text_seconds
                if isinstance(event, StreamFailure):
                    if event.generation is not None:
                        return event.generation, first_text_seconds
                    raise event.error
                if first_text_seconds is None:
                    first_text_seconds = time.perf_counter() - start
                print(event.text, end="", flush=True)
    finally:
        if first_text_seconds is not None:
            print(flush=True)
    raise InvalidInferenceResponseError("Stream ended without a final generation result.")


@contextmanager
def _command_errors() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        print(f"Invalid input or configuration: {error}", file=sys.stderr)
        raise typer.Exit(code=2) from None
    except InferenceError as error:
        print(f"ForgeMesh inference failed: {error}", file=sys.stderr)
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        print("ForgeMesh interrupted.", file=sys.stderr)
        raise typer.Exit(code=130) from None


@app.command()
def doctor(model: ModelOption = None) -> None:
    """Check local Ollama and model availability."""
    with _command_errors():
        settings = Settings.from_env(model_override=model)
        print(f"Platform: {platform.system()} {platform.machine()}")
        print(f"Model: {settings.model}")
        print(f"Socket timeout: {settings.timeout}s")
        print(f"Context size: {settings.context_size} tokens")
        print(f"Output limit: {settings.max_output_tokens} tokens")
        manifest = OllamaClient(settings=settings).check_model()
        print("Ollama is reachable and the configured model is listed.")
        print("Registry status: ready")
        print(f"Model digest: {manifest.digest}")
        print(f"Quantization: {manifest.quantization}")
        print(f"License: {manifest.license}")
        print(f"Capabilities: {', '.join(sorted(manifest.capabilities))}")


@app.command()
def ask(
    prompt: str,
    model: ModelOption = None,
    json_output: Annotated[bool, typer.Option("--json", help="Return a JSON result")] = False,
    stream: Annotated[bool, typer.Option("--stream", help="Display text as it arrives")] = False,
    structured: Annotated[bool, typer.Option("--structured", help="Return a validated action")] = False,
    async_mode: Annotated[bool, typer.Option("--async", help="Use async HTTP for buffered answers")] = False,
    task_kind: Annotated[TaskKind | None, typer.Option("--task-kind", help="Select a local model by task")] = None,
    deadline: Annotated[float | None, typer.Option("--deadline", help="Total synchronous request budget in seconds")] = None,
) -> None:
    """Ask the local Qwen model."""
    first_text_seconds = None
    with _command_errors():
        if sum((json_output, stream, structured)) > 1:
            raise ValueError("Choose one of --json, --stream, or --structured.")
        if async_mode and (stream or structured):
            raise ValueError("--async supports text and --json output only.")
        if task_kind is not None and (async_mode or stream):
            raise ValueError("--task-kind requires synchronous buffered generation.")
        if deadline is not None and async_mode:
            raise ValueError("--deadline requires synchronous generation.")

        settings = Settings.from_env(model_override=model)
        if async_mode:
            result = asyncio.run(ask_async(AsyncOllamaClient(settings), prompt))
        elif stream:
            gateway = Gateway(settings, runtime=OllamaRuntimeAdapter(OllamaClient))
            result, first_text_seconds = _print_stream(gateway.stream(GenerationRequest(prompt, deadline_seconds=deadline)))
        else:
            router = None
            if task_kind is not None and model is None:
                router = RuleBasedRouter(load_model_registry(), OllamaClient(settings=settings).model_inventory)
            gateway = Gateway(settings, runtime=OllamaRuntimeAdapter(OllamaClient), router=router)
            if structured:
                request = GenerationRequest(
                    structured_prompt(prompt), model_alias=model, response_schema=StructuredMessage.model_json_schema(),
                    task_kind=task_kind, deadline_seconds=deadline,
                )
                message = parse_structured_generation(gateway.generate(request))
                print(message.model_dump_json(indent=2))
                return
            result = gateway.generate(
                GenerationRequest(prompt, model_alias=model, task_kind=task_kind, deadline_seconds=deadline),
            )

    if json_output:
        print(json.dumps(
            result.json_payload(),
            indent=2,
            ensure_ascii=False,
        ))
    else:
        if not stream:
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
        raise typer.Exit(code=1)


def main() -> int:
    try:
        app(prog_name="forgemesh")
    except SystemExit as error:
        return int(error.code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
