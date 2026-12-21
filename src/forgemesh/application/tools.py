from collections.abc import Callable, Set
from dataclasses import dataclass

from pydantic import BaseModel

from forgemesh.inference.contracts import ToolCall, ToolObservation


@dataclass(frozen=True)
class _RegisteredTool:
    parameters: type[BaseModel]
    invoke: Callable[[dict[str, object]], int | str]
    description: str
    max_result_bytes: int


class ToolAuthorizationError(ValueError):
    """A proposed tool or resource is outside the application's allowlist."""


class ToolOutputLimitError(ValueError):
    """A tool result exceeds its configured output budget."""


class ToolRegistry:
    def __init__(self, *, allowed_tools: Set[str] | None = None) -> None:
        self._tools: dict[str, _RegisteredTool] = {}
        self._allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None

    def register[Arguments: BaseModel](
        self,
        name: str,
        parameters: type[Arguments],
        handler: Callable[[Arguments], int | str],
        *,
        description: str = "",
        max_result_bytes: int = 4096,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        if parameters.model_config.get("extra") != "forbid":
            raise ValueError("Tool argument schemas must forbid extra fields.")
        if type(max_result_bytes) is not int or max_result_bytes < 1:
            raise ValueError("Tool output limit must be a positive byte count.")

        def invoke(arguments: dict[str, object]) -> int | str:
            return handler(parameters.model_validate(arguments, strict=True))

        self._tools[name] = _RegisteredTool(parameters, invoke, description, max_result_bytes)

    def _is_allowed(self, name: str) -> bool:
        return self._allowed_tools is None or name in self._allowed_tools

    def describe(self) -> dict[str, dict]:
        return {
            name: {
                "parameters": tool.parameters.model_json_schema(),
                "description": tool.description,
                "max_result_bytes": tool.max_result_bytes,
            }
            for name, tool in self._tools.items()
            if self._is_allowed(name)
        }

    def definitions(self) -> dict[str, dict]:
        return {name: metadata["parameters"] for name, metadata in self.describe().items()}

    def dispatch(self, proposal: str) -> ToolObservation:
        call = ToolCall.model_validate_json(proposal)
        tool = self._tools.get(call.tool)
        if tool is None:
            raise ToolAuthorizationError("Proposed tool is not in the registry.")
        if not self._is_allowed(call.tool):
            raise ToolAuthorizationError("Proposed tool is not allowed for this run.")

        result = tool.invoke(call.args)
        observation = ToolObservation(call_id=call.call_id, tool=call.tool, result=result)
        if len(str(observation.result).encode("utf-8")) > tool.max_result_bytes:
            raise ToolOutputLimitError(f"Tool result exceeds its {tool.max_result_bytes}-byte limit.")
        return observation
