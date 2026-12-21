from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from forgemesh.inference.contracts import ToolCall, ToolObservation


@dataclass(frozen=True)
class _RegisteredTool:
    parameters: type[BaseModel]
    invoke: Callable[[dict[str, object]], int | str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register[Arguments: BaseModel](
        self,
        name: str,
        parameters: type[Arguments],
        handler: Callable[[Arguments], int | str],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        if parameters.model_config.get("extra") != "forbid":
            raise ValueError("Tool argument schemas must forbid extra fields.")

        def invoke(arguments: dict[str, object]) -> int | str:
            return handler(parameters.model_validate(arguments, strict=True))

        self._tools[name] = _RegisteredTool(parameters, invoke)

    def definitions(self) -> dict[str, dict]:
        return {name: tool.parameters.model_json_schema() for name, tool in self._tools.items()}

    def dispatch(self, proposal: str) -> ToolObservation:
        call = ToolCall.model_validate_json(proposal)
        tool = self._tools.get(call.tool)
        if tool is None:
            raise ValueError("Proposed tool is not in the registry.")

        result = tool.invoke(call.args)
        return ToolObservation(call_id=call.call_id, tool=call.tool, result=result)
