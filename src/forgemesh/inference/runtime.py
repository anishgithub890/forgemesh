"""Capability metadata and the in-process generation adapter contract."""

from dataclasses import dataclass
from typing import Literal, Protocol

from forgemesh.config import Settings

from .contracts import Generation, ModelClient
from .errors import UnsupportedRuntimeCapabilityError


RuntimeCapability = Literal["buffered", "response_schema"]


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
