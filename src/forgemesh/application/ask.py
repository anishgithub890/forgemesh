from collections.abc import Generator
from dataclasses import replace

from pydantic import ValidationError

from forgemesh.application.inference_queue import AsyncInferenceQueue
from forgemesh.inference.contracts import (
    AsyncModelClient,
    Generation,
    ModelClient,
    StreamingModelClient,
    StructuredMessage,
    StructuredModelClient,
)
from forgemesh.inference.errors import InvalidInferenceResponseError


class AskService:

    def __init__(self, client: ModelClient):
        self.client = client

    def ask(self, prompt: str) -> Generation:
        _validate_prompt(prompt)
        return self.client.generate(prompt)


async def ask_async(
    client: AsyncModelClient,
    prompt: str,
    *,
    queue: AsyncInferenceQueue | None = None,
    queue_timeout_seconds: float | None = None,
) -> Generation:
    _validate_prompt(prompt)
    if queue is None:
        if queue_timeout_seconds is not None:
            raise ValueError("A queue timeout requires an inference queue.")
        return await client.generate(prompt)
    async with queue.slot(timeout_seconds=queue_timeout_seconds) as waited:
        result = await client.generate(prompt)
    return replace(result, queue_wait_seconds=waited)


def stream_ask(
    client: StreamingModelClient, prompt: str
) -> Generator[str | Generation, None, None]:
    _validate_prompt(prompt)
    return client.stream(prompt)


def ask_structured(client: StructuredModelClient, prompt: str) -> StructuredMessage:
    result = client.generate(
        structured_prompt(prompt), schema=StructuredMessage.model_json_schema()
    )
    return parse_structured_generation(result)


def structured_prompt(prompt: str) -> str:
    _validate_prompt(prompt)
    return (
        "Return a JSON object with an action. Use a finish action with a short "
        "summary for direct answers. Use a tool_call for search_code only when "
        "the request explicitly asks to search a codebase.\n\n"
        f"User request:\n{prompt}"
    )


def parse_structured_generation(result: Generation) -> StructuredMessage:
    if not result.complete:
        raise InvalidInferenceResponseError("Structured generation did not finish.")

    try:
        return StructuredMessage.model_validate_json(result.content)
    except ValidationError as error:
        raise InvalidInferenceResponseError(
            "Structured response did not match the action schema."
        ) from error


def _validate_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")
