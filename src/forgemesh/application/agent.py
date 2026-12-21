from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import islice
from typing import Literal, Protocol

from forgemesh.application.ask import parse_structured_generation
from forgemesh.application.tools import ToolRegistry
from forgemesh.inference.contracts import (
    FinishAction,
    Generation,
    SearchCodeAction,
    SearchCodeArgs,
    ToolCall,
    ToolObservation,
)
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError


@dataclass(frozen=True)
class Action:
    proposal: FinishAction | SearchCodeAction
    observation: ToolObservation | None = None


@dataclass(frozen=True)
class Run:
    goal: str
    actions: tuple[Action, ...] = ()
    status: Literal["running", "finished", "rejected", "unresolved"] = "running"
    detail: str | None = None


class AgentClient(Protocol):
    def propose(self, run: Run) -> Generation:
        """Propose an action based on the current goal and observations."""
        ...


def run_read_only(client: AgentClient, goal: str, sources: Mapping[str, str]) -> Run:
    """Allow one search of a supplied in-memory fixture, followed by a finish."""
    if not goal.strip():
        raise ValueError("Agent goal cannot be empty.")
    run = Run(goal=goal)
    fixture = tuple(sources.items())

    def search_code(args: SearchCodeArgs) -> str:
        matches = (
            f"{label}:{number}: {line}"
            for label, source in fixture
            for number, line in enumerate(source.splitlines(), 1)
            if args.query in line
        )
        return "\n".join(islice(matches, args.limit))

    tools = ToolRegistry()
    tools.register("search_code", SearchCodeArgs, search_code)

    try:
        proposal = parse_structured_generation(client.propose(run)).action
        if isinstance(proposal, SearchCodeAction):
            call = ToolCall(
                type="tool_call", call_id="read-1", tool=proposal.tool, args=proposal.args.model_dump()
            )
            observation = tools.dispatch(call.model_dump_json())
            run = replace(run, actions=(Action(proposal, observation),))
            proposal = parse_structured_generation(client.propose(run)).action
            if isinstance(proposal, SearchCodeAction):
                return replace(run, status="unresolved", detail="The read step has already been used.")
    except InvalidInferenceResponseError as error:
        return replace(run, status="rejected", detail=str(error))
    except InferenceError as error:
        return replace(run, status="unresolved", detail=str(error))

    return replace(run, status="finished", actions=(*run.actions, Action(proposal)))
