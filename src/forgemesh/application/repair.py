"""Coordinate the read, proposal, and verification of one synthetic repair."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forgemesh.application.git_review import capture_review_base
from forgemesh.application.patches import MAX_PATCH_BYTES, PatchCandidate, validate_patch
from forgemesh.application.snapshot_tools import make_snapshot_registry
from forgemesh.application.tracing import LocalTracer, Span, Stage, trace_span
from forgemesh.application.verification import VerificationReport, verify_fixture_candidate
from forgemesh.executor import SandboxExecutor
from forgemesh.inference.contracts import FinishAction, Generation, SearchCodeAction, ToolCall
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError
from forgemesh.repository import Snapshot, SnapshotError, inspect_repository
from forgemesh.verification_fixture import SOURCE_PATH


class ProposePatchAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["propose_patch"]
    path: Annotated[str, Field(min_length=1, max_length=256)]
    diff: Annotated[str, Field(min_length=1, max_length=MAX_PATCH_BYTES)]


class RepairMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    action: Annotated[FinishAction | SearchCodeAction | ProposePatchAction, Field(discriminator="type")]


@dataclass(frozen=True)
class RepairContext:
    goal: str
    base_commit: str
    search_result: str | None = None


class RepairClient(Protocol):
    def propose(self, context: RepairContext) -> Generation:
        ...


@dataclass(frozen=True)
class RepairEvent:
    stage: Literal["proposal", "observation", "verification"]
    detail: str
    evidence: object | None = None


@dataclass(frozen=True)
class RepairReport:
    base_commit: str
    verdict: Literal["verified", "unresolved"] = "unresolved"
    detail: str = ""
    source_unchanged: bool = False
    trace: tuple[RepairEvent, ...] = ()
    candidate: PatchCandidate | None = None
    verification: VerificationReport | None = None


def _proposal(client: RepairClient, context: RepairContext) -> FinishAction | SearchCodeAction | ProposePatchAction:
    result = client.propose(context)
    if not result.complete:
        raise InvalidInferenceResponseError("The repair proposal did not finish.")
    try:
        return RepairMessage.model_validate_json(result.content).action
    except ValidationError as error:
        raise InvalidInferenceResponseError("The repair proposal did not match the action schema.") from error


def _run_pinned_repair(
    snapshot: Snapshot, goal: str, client: RepairClient, executor: SandboxExecutor,
    tracer: LocalTracer | None, root: Span | None,
) -> RepairReport:
    context = RepairContext(goal, snapshot.commit)
    report = RepairReport(snapshot.commit)
    trace: list[RepairEvent] = []

    try:
        with trace_span(tracer, Stage.MODEL, parent=root):
            first = _proposal(client, context)
        trace.append(RepairEvent("proposal", first.type))
        if not isinstance(first, SearchCodeAction):
            return replace(report, trace=tuple(trace), detail="The run ended before a snapshot search and verified patch.")

        with trace_span(tracer, Stage.RETRIEVAL, parent=root) as retrieval:
            tools = make_snapshot_registry(snapshot)
            call = ToolCall(type="tool_call", call_id="repair-search-1", tool=first.tool, args=first.args.model_dump())
            with trace_span(tracer, Stage.TOOL, parent=retrieval):
                observation = tools.dispatch(call.model_dump_json())
            assert isinstance(observation.result, str)
            matches = json.loads(observation.result)
        trace.append(RepairEvent("observation", observation.tool, matches))
        if not matches:
            return replace(report, trace=tuple(trace), detail="The snapshot search found no evidence for the repair.")

        with trace_span(tracer, Stage.MODEL, parent=root):
            second = _proposal(client, replace(context, search_result=observation.result))
        trace.append(RepairEvent("proposal", second.type))
        if not isinstance(second, ProposePatchAction):
            return replace(report, trace=tuple(trace), detail="The run ended before an independently verified patch.")

        with trace_span(tracer, Stage.VERIFICATION, parent=root) as check:
            candidate = validate_patch(snapshot, second.path, second.diff, allowed_paths={SOURCE_PATH})
            verification = verify_fixture_candidate(snapshot, candidate, executor)
            if check is not None and verification.verdict != "verified":
                check.mark_unresolved()
    except (ValueError, InferenceError) as error:
        return replace(report, trace=tuple(trace), detail=str(error))
    trace.append(RepairEvent("verification", verification.verdict, verification.candidate_sha256))
    return replace(
        report, verdict="verified" if verification.verdict == "verified" else "unresolved",
        detail=verification.detail, trace=tuple(trace), candidate=candidate, verification=verification,
    )


def repair_fixture(
    repo: Path, goal: str, client: RepairClient, executor: SandboxExecutor, *, tracer: LocalTracer | None = None,
) -> RepairReport:
    with trace_span(tracer, Stage.REPAIR) as root:
        if not goal.strip():
            raise ValueError("Repair goal cannot be empty.")
        report = _repair_and_check_source(repo, goal, client, executor, tracer, root)
        if root is not None and report.verdict != "verified":
            root.mark_unresolved()
        return report


def _repair_and_check_source(
    repo: Path, goal: str, client: RepairClient, executor: SandboxExecutor,
    tracer: LocalTracer | None, root: Span | None,
) -> RepairReport:
    with capture_review_base(repo, selected_paths={SOURCE_PATH}) as base:
        report = _run_pinned_repair(base.snapshot, goal, client, executor, tracer, root)
        try:
            source = inspect_repository(base.source_root)
        except SnapshotError as error:
            return replace(report, verdict="unresolved", detail=f"Source verification failed: {error}")
        if source.root != base.source_root or source.head != base.snapshot.commit or source.dirty:
            return replace(report, verdict="unresolved", detail="Source checkout changed during the repair run.")
        return replace(report, source_unchanged=True)
