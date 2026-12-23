"""Produce a single-file patch candidate from a scoped plan and source evidence."""

import json
from collections.abc import Collection, Iterable

from pydantic import ValidationError

from forgemesh.application.patches import PatchCandidate, PatchRejected, ProposePatchAction, validate_patch
from forgemesh.application.workflow.planner import TaskPlan
from forgemesh.context_packing import pack_context
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.repository import Snapshot
from forgemesh.source_evidence import VerifiedEvidence
from forgemesh.vector_index import IndexScope


def develop_patch(
    client: StructuredModelClient,
    scope: IndexScope,
    snapshot: Snapshot,
    plan: TaskPlan,
    evidence: Iterable[VerifiedEvidence],
    *,
    task: str,
    allowed_paths: Collection[str],
    window: int = 4096,
    output_tokens: int = 512,
) -> PatchCandidate:
    """Validate a proposed edit without applying it to the snapshot or checkout."""
    if not task.strip():
        raise ValueError("Development task cannot be empty.")
    planned_edits = {path for step in plan.steps if step.action == "propose_change" for path in step.paths}
    if isinstance(allowed_paths, str) or not planned_edits or not planned_edits.issubset(allowed_paths):
        raise PatchRejected("The plan has no edit or requests an edit outside the approved scope.")

    plan_paths = frozenset(plan.scope)
    context = json.dumps({
        "task": task,
        "plan": plan.model_dump(mode="json"),
        "approved_edit_paths": sorted(planned_edits),
    })
    schema = ProposePatchAction.model_json_schema()
    packed = pack_context(
        scope, snapshot, (item.candidate for item in evidence if item.candidate.chunk.path in plan_paths),
        task=(
            "Propose one unified diff for a single approved edit path with source evidence. "
            "Use plain a/ and b/ diff headers and a trailing newline.\n" + context
        ),
        window=window, output_tokens=output_tokens, response_schema=schema,
    )
    cited_edits = planned_edits.intersection(item.citation.path for item in packed.evidence)
    if packed.prompt is None or not cited_edits:
        raise PatchRejected("No planned edit has verified source evidence in the developer context.")

    result = client.generate(packed.prompt, schema=schema)
    if not result.complete:
        raise InvalidInferenceResponseError("The developer did not complete the patch proposal.")
    try:
        action = ProposePatchAction.model_validate_json(result.content)
    except ValidationError as error:
        raise InvalidInferenceResponseError("The developer response did not match the patch schema.") from error
    return validate_patch(snapshot, action.path, action.diff, allowed_paths=cited_edits)
