"""Validate bundled model manifests and compare them with local Ollama inventory."""

from importlib.resources import files
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_serializer, model_validator

from forgemesh.config import APPROVED_MODELS

from .errors import InvalidInferenceResponseError, ModelRevisionError, ModelUnavailableError
from .runtime import RuntimeCapability


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    alias: str
    digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    runtime: Literal["ollama"]
    quantization: Annotated[str, Field(pattern=r"^Q[0-9]+(?:_[A-Z0-9]+)+$")]
    context_limit: Annotated[int, Field(ge=1024, le=8192)]
    capabilities: frozenset[RuntimeCapability]
    license: Literal["Apache-2.0"]
    source_url: str

    @field_serializer("capabilities", when_used="json")
    def serialize_capabilities(self, capabilities: frozenset[RuntimeCapability]) -> list[RuntimeCapability]:
        return sorted(capabilities)

    @model_validator(mode="after")
    def validate_alias_and_source(self) -> "ModelManifest":
        if self.alias not in APPROVED_MODELS:
            raise ValueError("Unapproved model alias.")
        if self.source_url != f"https://ollama.com/library/{self.alias}":
            raise ValueError("Manifest source must be the Ollama library entry for its approved alias.")
        if "buffered" not in self.capabilities:
            raise ValueError("Generation manifests must support buffered inference.")
        return self


class ModelRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1]
    models: Annotated[tuple[ModelManifest, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_unique_aliases(self) -> "ModelRegistry":
        if len({entry.alias for entry in self.models}) != len(self.models):
            raise ValueError("The model registry contains duplicate aliases.")
        return self

    def require(self, alias: str) -> ModelManifest:
        manifest = next((entry for entry in self.models if entry.alias == alias), None)
        if manifest is None:
            raise ModelUnavailableError(f"Model {alias} has no approved registry manifest.")
        return manifest


def load_model_registry() -> ModelRegistry:
    try:
        return ModelRegistry.model_validate_json(files(__package__).joinpath("model_registry.json").read_bytes())
    except (OSError, ValidationError) as error:
        raise ValueError(f"The bundled model registry is invalid: {error}") from error


def verify_installed_model(manifest: ModelManifest, inventory: dict) -> None:
    models = inventory.get("models")
    if not isinstance(models, list):
        raise InvalidInferenceResponseError("Ollama returned an invalid model list.")
    matches = []
    for model in models:
        name = model.get("name", model.get("model")) if isinstance(model, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise InvalidInferenceResponseError("Ollama returned an invalid model entry.")
        if name == manifest.alias:
            matches.append(model)
    if not matches:
        raise ModelUnavailableError(
            f"Model {manifest.alias} is unavailable in local Ollama. Run `ollama pull {manifest.alias}`."
        )
    if len(matches) != 1:
        raise InvalidInferenceResponseError("Ollama returned duplicate entries for the configured model.")
    installed = matches[0]
    if installed.get("digest") != manifest.digest:
        raise ModelRevisionError(f"Installed digest for {manifest.alias} does not match the approved registry revision.")
    details = installed.get("details")
    if not isinstance(details, dict) or details.get("quantization_level") != manifest.quantization:
        raise ModelRevisionError(f"Installed quantization for {manifest.alias} does not match the approved registry.")
