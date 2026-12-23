"""Select the first ready local model in the requested task's priority list."""

from collections.abc import Callable
from enum import StrEnum

from forgemesh.inference.errors import ModelRevisionError, ModelUnavailableError, NoRouteError
from forgemesh.inference.model_registry import ModelManifest, ModelRegistry, verify_installed_model
from forgemesh.inference.runtime import RuntimeCapability


class TaskKind(StrEnum):
    CHAT = "chat"
    CODE = "code"
    REASONING = "reasoning"


MODEL_PRIORITIES = {
    TaskKind.CHAT: ("qwen3:4b-instruct", "qwen3:4b"),
    TaskKind.CODE: ("qwen3:4b", "qwen3:4b-instruct"),
    TaskKind.REASONING: ("qwen3:4b-thinking", "qwen3:4b"),
}


class RuleBasedRouter:
    def __init__(self, registry: ModelRegistry, read_inventory: Callable[[], dict]):
        self._registry = registry
        self._read_inventory = read_inventory

    def select(
        self,
        task_kind: TaskKind,
        *,
        required_tokens: int = 0,
        required_capabilities: frozenset[RuntimeCapability] = frozenset({"buffered"}),
        excluded_alias: str | None = None,
    ) -> ModelManifest:
        try:
            candidates = MODEL_PRIORITIES[TaskKind(task_kind)]
        except ValueError as error:
            raise ValueError(f"Unknown routing task kind {task_kind!r}.") from error
        inventory = self._read_inventory()
        rejected = []
        for alias in candidates:
            if alias == excluded_alias:
                rejected.append(f"{alias} was excluded")
                continue
            try:
                manifest = self._registry.require(alias)
                verify_installed_model(manifest, inventory)
            except (ModelUnavailableError, ModelRevisionError):
                rejected.append(f"{alias} is unavailable or unapproved")
                continue
            missing = required_capabilities - manifest.capabilities
            if missing:
                rejected.append(f"{alias} lacks {', '.join(sorted(missing))}")
                continue
            if required_tokens > manifest.context_limit:
                rejected.append(f"{alias} allows {manifest.context_limit} context tokens, needs {required_tokens}")
                continue
            return manifest
        raise NoRouteError(f"No compatible local model for {task_kind}. {'. '.join(rejected)}.")
