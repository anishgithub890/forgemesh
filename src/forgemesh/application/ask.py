from collections.abc import Generator

from pydantic import ValidationError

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


async def ask_async(client: AsyncModelClient, prompt: str) -> Generation:
    _validate_prompt(prompt)
    return await client.generate(prompt)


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
