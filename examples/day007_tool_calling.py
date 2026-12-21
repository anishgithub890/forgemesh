"""Run an offline round trip using a scripted model and two local demo tools."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from forgemesh.application.tools import ToolRegistry
from forgemesh.inference.contracts import ToolCall, ToolObservation


Operand = Annotated[int, Field(ge=-1_000_000, le=1_000_000)]


class MultiplyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: Operand
    right: Operand


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    term: Literal["cache hit", "token"]


def multiply(args: MultiplyArgs) -> int:
    return args.left * args.right


def lookup(args: LookupArgs) -> str:
    definitions = {
        "cache hit": "A request is served from the cache.",
        "token": "A unit of text processed by the model.",
    }
    return definitions[args.term]


@dataclass(frozen=True)
class ScriptedModel:
    call: ToolCall

    def propose(self, tools: dict[str, dict]) -> str:
        if self.call.tool not in tools:
            raise ValueError("The scripted tool was not offered.")
        return self.call.model_dump_json()

    def respond(self, observation: ToolObservation) -> str:
        if (observation.call_id, observation.tool) != (self.call.call_id, self.call.tool):
            raise ValueError("Observation does not match the proposed call.")
        return f"{observation.tool} returned {observation.result}"


def main() -> None:
    tools = ToolRegistry()
    tools.register("multiply", MultiplyArgs, multiply)
    tools.register("lookup", LookupArgs, lookup)
    calls = (
        ToolCall(type="tool_call", call_id="demo-1", tool="multiply", args={"left": 18, "right": 7}),
        ToolCall(type="tool_call", call_id="demo-2", tool="lookup", args={"term": "cache hit"}),
    )
    for call in calls:
        model = ScriptedModel(call)
        proposal = model.propose(tools.definitions())
        observation = tools.dispatch(proposal)
        print(f"Proposal: {proposal}")
        print(f"Observation: {observation.model_dump_json()}")
        print(f"Reply: {model.respond(observation)}")


if __name__ == "__main__":
    main()
