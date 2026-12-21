import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from forgemesh.application.ask import parse_structured_generation
from forgemesh.application.tools import ToolAuthorizationError, ToolOutputLimitError, ToolRegistry
from forgemesh.inference.contracts import (
    FinishAction,
    Generation,
    SearchCodeAction,
    ToolCall,
    ToolObservation,
)
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError


@dataclass(frozen=True)
class LoopBudget:
    max_steps: int = 2
    max_seconds: float = 5.0
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("Step budget must be a positive integer.")
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("Wall-time budget must be positive and finite.")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("Token budget must be a positive integer.")


@dataclass(frozen=True)
class Action:
    proposal: FinishAction | SearchCodeAction
    observation: ToolObservation | None = None


StopReason = Literal[
    "step_budget", "time_budget", "token_budget", "token_usage_unavailable",
    "invalid_proposal", "adapter_failure", "tool_rejected",
]


@dataclass(frozen=True)
class Run:
    goal: str
    actions: tuple[Action, ...] = ()
    status: Literal["running", "finished", "rejected", "unresolved"] = "running"
    detail: str | None = None
    steps: int = 0
    tokens_used: int | None = 0
    stop_reason: StopReason | None = None


class AgentClient(Protocol):
    def propose(self, run: Run) -> Generation:
        """Propose an action based on the current goal and observations."""
        ...


def _account_tokens(previous: int | None, generation: Generation) -> int | None:
    if previous is None or generation.input_tokens is None or generation.output_tokens is None:
        return None
    return previous + generation.input_tokens + generation.output_tokens


def run_loop(
    client: AgentClient,
    goal: str,
    tools: ToolRegistry,
    budget: LoopBudget,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> Run:
    if not goal.strip():
        raise ValueError("Agent goal cannot be empty.")
    run = Run(goal=goal)
    deadline = clock() + budget.max_seconds

    def stop(reason: StopReason, detail: str) -> Run:
        return replace(run, status="unresolved", stop_reason=reason, detail=detail)

    for step in range(1, budget.max_steps + 1):
        if clock() >= deadline:
            return stop("time_budget", "Wall-time budget exhausted.")

        run = replace(run, steps=step)
        try:
            generation = client.propose(run)
        except InferenceError as error:
            return replace(stop("adapter_failure", str(error)), tokens_used=None)

        run = replace(run, tokens_used=_account_tokens(run.tokens_used, generation))
        if budget.max_tokens is not None:
            if run.tokens_used is None:
                return stop("token_usage_unavailable", "The model did not report complete token usage.")
            if run.tokens_used > budget.max_tokens:
                return stop("token_budget", "The model response exceeded the token budget.")

        try:
            proposal = parse_structured_generation(generation).action
        except InvalidInferenceResponseError as error:
            return replace(run, status="rejected", stop_reason="invalid_proposal", detail=str(error))

        if clock() >= deadline:
            return stop("time_budget", "Wall-time budget exhausted.")
        if isinstance(proposal, FinishAction):
            return replace(run, status="finished", actions=(*run.actions, Action(proposal)))
        if step == budget.max_steps:
            break
        if budget.max_tokens is not None and run.tokens_used == budget.max_tokens:
            return stop("token_budget", "No tokens remain for a finish decision.")

        call = ToolCall(
            type="tool_call", call_id=f"read-{run.steps}", tool=proposal.tool, args=proposal.args.model_dump()
        )
        try:
            observation = tools.dispatch(call.model_dump_json())
        except (ToolAuthorizationError, ToolOutputLimitError) as error:
            return replace(run, status="rejected", stop_reason="tool_rejected", detail=str(error))
        run = replace(run, actions=(*run.actions, Action(proposal, observation)))

    return stop("step_budget", "No model step remains for a finish decision.")
