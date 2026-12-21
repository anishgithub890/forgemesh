from collections.abc import Generator

from forgemesh.inference.contracts import (
    Generation,
    ModelClient,
    StreamingModelClient,
)


class AskService:

    def __init__(self, client: ModelClient):
        self.client = client

    def ask(self, prompt: str) -> Generation:
        _validate_prompt(prompt)
        return self.client.generate(prompt)


def stream_ask(
    client: StreamingModelClient, prompt: str
) -> Generator[str | Generation, None, None]:
    _validate_prompt(prompt)
    return client.stream(prompt)


def _validate_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")
