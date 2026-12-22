"""In-process gateway for buffered generation through the approved local route."""

from dataclasses import dataclass, replace
from typing import Protocol

from forgemesh.config import OLLAMA_ENDPOINT, Settings
from forgemesh.inference.contracts import Generation, ModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.inference.token_budget import validate_prompt_budget


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model_alias: str | None = None
    endpoint: str = OLLAMA_ENDPOINT


class LocalClientFactory(Protocol):
    def __call__(self, *, settings: Settings) -> ModelClient:
        """Create the trusted local adapter for the selected settings."""
        ...


class Gateway:
    def __init__(self, settings: Settings, client_factory: LocalClientFactory):
        self._settings = settings
        self._client_factory = client_factory

    def generate(self, request: GenerationRequest) -> Generation:
        if request.endpoint != OLLAMA_ENDPOINT:
            raise ValueError("Gateway generation requires the configured loopback Ollama endpoint.")
        settings = (
            self._settings if request.model_alias is None
            else replace(self._settings, model=request.model_alias)
        )
        if not request.prompt.strip():
            raise ValueError("Prompt cannot be empty")
        validate_prompt_budget(
            request.prompt, context_size=settings.context_size, max_output_tokens=settings.max_output_tokens,
        )
        result = self._client_factory(settings=settings).generate(request.prompt)
        if result.model != settings.model:
            raise InvalidInferenceResponseError("The local runtime returned a different model than requested.")
        return result
