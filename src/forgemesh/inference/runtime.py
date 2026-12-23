"""Capability metadata and the in-process generation adapter contract."""

from collections.abc import Generator
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from forgemesh.config import Settings

from .contracts import Generation, ModelClient
from .errors import UnsupportedRuntimeCapabilityError


RuntimeCapability = Literal["buffered", "response_schema", "stream"]


@dataclass(frozen=True)
class RuntimeMetadata:
    name: str
    capabilities: frozenset[RuntimeCapability]


class RuntimeAdapter(Protocol):
    @property
    def metadata(self) -> RuntimeMetadata:
        ...

    def generate(self, prompt: str, *, settings: Settings, schema: dict | None = None) -> Generation:
        ...


@runtime_checkable
class StreamingRuntimeAdapter(RuntimeAdapter, Protocol):
    def stream(
        self, prompt: str, *, settings: Settings, schema: dict | None = None,
    ) -> Generator[str | Generation, None, None]:
        ...


@runtime_checkable
class CacheRevisionRuntime(RuntimeAdapter, Protocol):
    def cache_model_revision(self, settings: Settings, schema: dict | None) -> str:
        """Return the verified revision of the selected local model."""
        ...


class LocalClientFactory(Protocol):
    def __call__(self, *, settings: Settings) -> ModelClient:
        """Create a trusted local adapter for the selected settings."""
        ...


class BufferedRuntimeAdapter:
    """Expose the original buffered client factory through the runtime contract."""

    metadata = RuntimeMetadata("buffered-client", frozenset({"buffered"}))

    def __init__(self, factory: LocalClientFactory):
        self._factory = factory

    def generate(self, prompt: str, *, settings: Settings, schema: dict | None = None) -> Generation:
        if schema is not None:
            raise UnsupportedRuntimeCapabilityError("The buffered runtime cannot enforce a response schema.")
        return self._factory(settings=settings).generate(prompt)
