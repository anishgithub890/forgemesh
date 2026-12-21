from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    model: str
    content: str
    input_tokens: int | None
    output_tokens: int | None
    duration_seconds: float
    finish_reason: str | None

    @property
    def complete(self) -> bool:
        return self.finish_reason == "stop"


class ModelClient(Protocol):

    def generate(self, prompt: str) -> Generation:
        ...