"""Compare independent baseline and candidate evidence for the approved fixture."""

import hashlib
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError
from typing import Literal

from forgemesh.application.patches import PatchCandidate, PatchRejected, propose_patch
from forgemesh.executor import (
    CheckResult, ExecutionResult, SandboxExecutor, SandboxUnavailable, grader_manifest_digest, grader_revision,
)
from forgemesh.repository import Snapshot, SnapshotError
from forgemesh.verification_fixture import (
    ACCEPTANCE_ID,
    BASELINE_PROFILE,
    BASELINE_SOURCE,
    CANDIDATE_PROFILE,
    REGRESSION_ID,
    REPAIRED_SOURCE,
    SOURCE_PATH,
)


@dataclass(frozen=True)
class StageEvidence:
    profile: str
    status: str
    exit_code: int
    checks: tuple[CheckResult, ...] | None
    failure_ids: tuple[str, ...]
    duration_seconds: float
    output_sha256: str
    output_truncated: bool
    grader_manifest_sha256: str | None = None
    grader_integrity: bool | None = None


@dataclass(frozen=True)
class VerificationReport:
    base_commit: str
    candidate_sha256: str | None
    profile_revision: str | None = None
    baseline: StageEvidence | None = None
    candidate: StageEvidence | None = None
    verdict: Literal["verified", "failed", "inconclusive"] = "inconclusive"
    detail: str = ""


def _evidence(profile: str, result: ExecutionResult) -> StageEvidence:
    return StageEvidence(
        profile, result.status, result.exit_code, result.checks,
        tuple(check.test_id for check in result.checks or () if check.outcome in {"failed", "error"}),
        result.duration_seconds, hashlib.sha256(result.output.encode()).hexdigest(), result.output_truncated,
        result.grader_manifest_sha256, result.grader_integrity,
    )


def completed_fixture_checks(stage: StageEvidence) -> dict[str, str] | None:
    expected = {REGRESSION_ID, ACCEPTANCE_ID}
    checks = stage.checks or ()
    outcomes = {item.test_id: item.outcome for item in checks}
    if len(checks) != len(expected) or outcomes.keys() != expected:
        return None
    if any(outcome not in {"passed", "failed"} for outcome in outcomes.values()):
        return None
    failed = "failed" in outcomes.values()
    if (stage.status, stage.exit_code) != (("failed", 1) if failed else ("passed", 0)):
        return None
    return outcomes


def verify_fixture_candidate(
    snapshot: Snapshot,
    candidate: PatchCandidate,
    executor: SandboxExecutor,
    *,
    candidate_timeout_seconds: float = 10.0,
    require_grader_integrity: bool = False,
) -> VerificationReport:
    try:
        digest = hashlib.sha256(candidate.diff.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return VerificationReport(snapshot.commit, None, verdict="failed", detail="Candidate diff is not UTF-8.")
    report = VerificationReport(snapshot.commit, digest)

    if candidate.path != SOURCE_PATH:
        return replace(report, verdict="failed", detail="The grader only accepts edits to src/stats.py.")
    try:
        if snapshot.read_text(SOURCE_PATH) != BASELINE_SOURCE:
            return replace(report, verdict="failed", detail="Snapshot does not match the approved baseline fixture.")
        expected = propose_patch(snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})
    except (SnapshotError, PatchRejected) as error:
        return replace(report, verdict="failed", detail=str(error))
    if candidate != expected:
        return replace(report, verdict="failed", detail="Candidate does not match the approved repair fixture.")

    try:
        report = replace(report, profile_revision=grader_revision())
        baseline = _evidence(BASELINE_PROFILE, executor.run(BASELINE_PROFILE))
        report = replace(report, baseline=baseline)
        if not _grader_matches(baseline, require_grader_integrity):
            return replace(report, verdict="failed", detail="Baseline grader manifest integrity failed.")
        if completed_fixture_checks(baseline) != {REGRESSION_ID: "passed", ACCEPTANCE_ID: "failed"}:
            return replace(report, detail="Baseline did not establish the expected failure and regression pass.")

        result = executor.run(CANDIDATE_PROFILE, timeout_seconds=candidate_timeout_seconds)
        stage = _evidence(CANDIDATE_PROFILE, result)
    except (SandboxUnavailable, PackageNotFoundError) as error:
        return replace(report, detail=f"Grader is unavailable: {error}")

    report = replace(report, candidate=stage)
    if not _grader_matches(stage, require_grader_integrity):
        return replace(report, verdict="failed", detail="Candidate grader manifest integrity failed.")
    outcomes = completed_fixture_checks(stage)
    if outcomes is None:
        return replace(report, detail=f"Candidate check did not produce complete evidence (status: {stage.status}).")
    if stage.failure_ids:
        return replace(report, verdict="failed", detail="The candidate failed an independent check.")
    return replace(report, verdict="verified", detail="Acceptance and regression checks passed.")


def _grader_matches(stage: StageEvidence, required: bool) -> bool:
    if stage.grader_integrity is None and stage.grader_manifest_sha256 is None:
        return not required
    return stage.grader_integrity is True and stage.grader_manifest_sha256 == grader_manifest_digest()
