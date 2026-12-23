from collections.abc import Generator
from dataclasses import asdict, dataclass
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .errors import InferenceError


@dataclass(frozen=True)
class Generation:
    model: str
    content: str
    input_tokens: int | None
    output_tokens: int | None
    duration_seconds: float
    finish_reason: str | None
    decode_duration_ns: int | None = None
    load_duration_ns: int | None = None
    queue_wait_seconds: float | None = None
    cache_hit: bool = False

    @property
    def complete(self) -> bool:
        return self.finish_reason == "stop"

    def json_payload(self) -> dict:
        payload = asdict(self)
        del payload["decode_duration_ns"]
        del payload["load_duration_ns"]
        del payload["queue_wait_seconds"]
        del payload["cache_hit"]
        payload["complete"] = self.complete
        return payload


@dataclass(frozen=True)
class StreamText:
    text: str


@dataclass(frozen=True)
class StreamComplete:
    generation: Generation


@dataclass(frozen=True)
class StreamFailure:
    error: InferenceError
    partial: bool
    generation: Generation | None = None


StreamEvent = StreamText | StreamComplete | StreamFailure


class ModelClient(Protocol):

    def generate(self, prompt: str) -> Generation:
        ...


class AsyncModelClient(Protocol):

    async def generate(self, prompt: str) -> Generation:
        ...


class StreamingModelClient(Protocol):

    def stream(self, prompt: str) -> Generator[str | Generation, None, None]:
        """Yield text fragments followed by one final generation result."""
        ...


class StructuredModelClient(Protocol):

    def generate(self, prompt: str, *, schema: dict) -> Generation:
        ...


class _StructuredModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FinishAction(_StructuredModel):
    type: Literal["finish"]
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SearchCodeArgs(_StructuredModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
    limit: Annotated[int, Field(ge=1, le=10)]


class SearchCodeAction(_StructuredModel):
    type: Literal["tool_call"]
    tool: Literal["search_code"]
    args: SearchCodeArgs


class StructuredMessage(_StructuredModel):
    action: Annotated[FinishAction | SearchCodeAction, Field(discriminator="type")]


CallId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class ToolCall(_StructuredModel):
    type: Literal["tool_call"]
    call_id: CallId
    tool: str
    args: dict[str, object]


class ToolObservation(_StructuredModel):
    call_id: CallId
    tool: str
    result: int | str
