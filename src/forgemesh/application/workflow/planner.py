"""Create a typed plan against caller-approved repository paths."""

import json
from collections.abc import Collection
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.repository import SnapshotError, _check_path


class PlanScopeError(ValueError):
    """Planning requested a path outside the approved repository scope."""


Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
PlanPath = Annotated[str, StringConstraints(min_length=1, max_length=256)]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    action: Literal["inspect", "propose_change", "verify"]
    objective: Description
    paths: Annotated[tuple[PlanPath, ...], Field(min_length=1, max_length=8)]
    acceptance_checks: Annotated[tuple[Description, ...], Field(min_length=1, max_length=4)]


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    steps: Annotated[tuple[PlanStep, ...], Field(min_length=1, max_length=8)]

    @property
    def scope(self) -> tuple[str, ...]:
        return tuple(sorted({path for step in self.steps for path in step.paths}))


def plan_task(
    client: StructuredModelClient, task: str, *, repository_summary: str, allowed_paths: Collection[str],
) -> TaskPlan:
    """Request a plan and check its declared scope without executing any steps."""
    if not task.strip():
        raise ValueError("Planning task cannot be empty.")
    if isinstance(allowed_paths, str) or not allowed_paths:
        raise PlanScopeError("Planning requires a collection of approved repository paths.")
    approved = frozenset(allowed_paths)
    for path in approved:
        try:
            _check_path(path)
        except SnapshotError as error:
            raise PlanScopeError("The approved scope contains a blocked or noncanonical path.") from error
        if len(path) > 256 or any(ord(character) < 32 for character in path):
            raise PlanScopeError("The approved scope contains a path outside the plan format.")

    context = json.dumps({
        "task": task, "repository_summary": repository_summary, "allowed_paths": sorted(approved),
    })
    result = client.generate(
        "Return a plan with ordered steps and observable acceptance checks. "
        "For a change request, inspect the relevant behavior, propose the change, then describe verification. "
        "For a read-only task, omit change steps. "
        "Use only the supplied repository paths. Describe proposed work without executing it.\n" + context,
        schema=TaskPlan.model_json_schema(),
    )
    if not result.complete:
        raise InvalidInferenceResponseError("The model did not complete the plan.")
    try:
        plan = TaskPlan.model_validate_json(result.content)
    except ValidationError as error:
        raise InvalidInferenceResponseError("The model plan did not match the plan schema.") from error

    if any(path not in approved for path in plan.scope):
        raise PlanScopeError("The model requested a path outside the approved planning scope.")
    return plan
