"""Retry a failed statistics candidate using bounded, structured feedback."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from forgemesh.application.patches import PatchCandidate, PatchRejected
from forgemesh.application.verification import VerificationReport, completed_fixture_checks
from forgemesh.inference.errors import InferenceError
from forgemesh.verification_fixture import CANDIDATE_PROFILE


@dataclass(frozen=True)
class RepairFeedback:
    failed_checks: tuple[str, ...]
    remaining_repairs: int


StopReason = Literal[
    "repeated_failure", "budget_exhausted", "no_actionable_failure", "evidence_mismatch",
    "candidate_unchanged", "candidate_out_of_scope", "repair_rejected",
]


@dataclass(frozen=True)
class DebugReport:
    status: Literal["verified", "unresolved"]
    candidate: PatchCandidate
    verification: VerificationReport | None
    repairs_attempted: int
    stop_reason: StopReason | None = None


def _failed_checks(report: VerificationReport) -> tuple[str, ...]:
    stage = report.candidate
    if report.verdict != "failed" or stage is None or stage.profile != CANDIDATE_PROFILE:
        return ()
    checks = completed_fixture_checks(stage)
    return tuple(sorted(test_id for test_id, outcome in (checks or {}).items() if outcome == "failed"))


def debug_candidate(
    candidate: PatchCandidate,
    *,
    verify: Callable[[PatchCandidate], VerificationReport],
    repair: Callable[[PatchCandidate, RepairFeedback], PatchCandidate],
    max_repairs: int = 2,
) -> DebugReport:
    """Use trusted verifier outcomes to decide whether to request a replacement."""
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError("The repair limit must be a nonnegative integer.")
    seen: set[tuple[str, ...]] = set()
    repairs_attempted = 0
    while True:
        report = verify(candidate)
        if (report.base_commit, report.candidate_sha256) != (candidate.base_commit, candidate.diff_sha256):
            return DebugReport("unresolved", candidate, None, repairs_attempted, "evidence_mismatch")
        if report.verdict == "verified":
            return DebugReport("verified", candidate, report, repairs_attempted)

        failures = _failed_checks(report)
        if not failures:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "no_actionable_failure")
        if failures in seen:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "repeated_failure")
        remaining = max_repairs - repairs_attempted
        if not remaining:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "budget_exhausted")

        seen.add(failures)
        repairs_attempted += 1
        try:
            revised = repair(candidate, RepairFeedback(failures, remaining))
        except (PatchRejected, InferenceError):
            return DebugReport("unresolved", candidate, report, repairs_attempted, "repair_rejected")
        if (revised.base_commit, revised.path) != (candidate.base_commit, candidate.path):
            return DebugReport("unresolved", candidate, report, repairs_attempted, "candidate_out_of_scope")
        if revised.diff_sha256 == candidate.diff_sha256:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "candidate_unchanged")
        candidate = revised
