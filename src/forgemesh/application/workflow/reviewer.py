"""Collect source-cited review findings while preserving independent verification."""

import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from forgemesh.application.patches import PatchCandidate, validate_patch
from forgemesh.application.verification import VerificationReport, completed_fixture_checks
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.repository import Snapshot, SnapshotError


class ReviewRejected(InvalidInferenceResponseError):
    """The review requested forbidden authority or supplied invalid evidence."""


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    severity: Literal["info", "low", "medium", "high", "critical"]
    path: Annotated[str, Field(min_length=1, max_length=256)]
    start_line: Annotated[int, Field(ge=1)]
    end_line: Annotated[int, Field(ge=1)]
    evidence: Annotated[str, Field(min_length=1, max_length=1000)]
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class ReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    findings: Annotated[tuple[ReviewFinding, ...], Field(max_length=8)]


@dataclass(frozen=True)
class ReviewReport:
    verification: VerificationReport
    findings: tuple[ReviewFinding, ...]


def review_source(snapshot: Snapshot, candidate: PatchCandidate, verification: VerificationReport) -> str:
    if (verification.base_commit, verification.candidate_sha256) != (snapshot.commit, candidate.diff_sha256):
        raise SnapshotError("Verification does not match the review candidate and pinned base.")
    if validate_patch(snapshot, candidate.path, candidate.diff, allowed_paths={candidate.path}) != candidate:
        raise SnapshotError("The review candidate does not match its pinned source and diff.")
    return snapshot.read_text(candidate.path)


def validate_findings(path: str, source: str, findings: tuple[ReviewFinding, ...]) -> None:
    lines = source.split("\n")[:-1]
    for finding in findings:
        if (
            finding.path != path or not 1 <= finding.start_line <= finding.end_line <= len(lines)
            or finding.end_line - finding.start_line >= 20
            or finding.evidence != "\n".join(lines[finding.start_line - 1:finding.end_line])
        ):
            raise ReviewRejected("A finding does not match its cited base-source range.")


def review_candidate(
    client: StructuredModelClient,
    snapshot: Snapshot,
    candidate: PatchCandidate,
    verification: VerificationReport,
    *,
    task: str,
) -> ReviewReport:
    if not task.strip():
        raise ValueError("Review task cannot be empty.")
    source = review_source(snapshot, candidate, verification)
    context = json.dumps({
        "task": task,
        "path": candidate.path,
        "base_commit": snapshot.commit,
        "base_source": source,
        "diff": candidate.diff,
        "verification": {
            "verdict": verification.verdict,
            "checks": completed_fixture_checks(verification.candidate) if verification.candidate else None,
        },
    })
    result = client.generate(
        "Return review findings with severity and evidence quoted exactly from inclusive base-source lines. "
        "Use at most 20 lines per finding. The verification verdict is authoritative.\n" + context,
        schema=ReviewResponse.model_json_schema(),
    )
    if not result.complete:
        raise ReviewRejected("The review response was incomplete.")
    try:
        response = ReviewResponse.model_validate_json(result.content)
    except ValidationError as error:
        raise ReviewRejected("The review must contain findings only.") from error

    validate_findings(candidate.path, source, response.findings)
    return ReviewReport(verification, response.findings)
