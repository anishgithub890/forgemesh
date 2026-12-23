"""Coordinate the bounded read-only workflow under its transition policy."""

from dataclasses import dataclass, field
from typing import Literal

from forgemesh.application.workflow.loop import LoopBudget, Run
from forgemesh.application.workflow.state_machine import IllegalTransitionError, Stage, transition


class RoleDeniedError(ValueError):
    """The requested role is outside this workflow's authority."""


@dataclass(frozen=True)
class Assignment:
    stage: Stage
    role: Literal["research"]


@dataclass(frozen=True)
class Supervisor:
    budget: LoopBudget = field(default_factory=LoopBudget)

    def assign(self, current: Stage, requested_role: str) -> Assignment:
        if requested_role != "research":
            raise RoleDeniedError("Only the research role is available in the read-only workflow.")
        return Assignment(transition(current, Stage.ACTING), "research")

    def outcome(self, current: Stage, run: Run) -> Stage:
        if run.status == "running":
            raise IllegalTransitionError("A running result cannot end the workflow.")
        return transition(current, run.status)
