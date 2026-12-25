"""Retry a failed statistics candidate using bounded, structured feedback."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from forgemesh.application.patches import PatchCandidate, PatchRejected
from forgemesh.application.verification import VerificationReport, completed_fixture_checks
from forgemesh.inference.errors import InferenceError
from forgemesh.verification_fixture import ACCEPTANCE_ID, CANDIDATE_PROFILE, REGRESSION_ID


class FailureCategory(StrEnum):
    NO_FAILURE = "no_failure"
    ACCEPTANCE = "acceptance_failure"
    REGRESSION = "regression_failure"
    MULTIPLE_CHECKS = "multiple_check_failures"
    CANDIDATE_REJECTED = "candidate_rejected"
    VERIFICATION_TIMEOUT = "verification_timeout"
    VERIFICATION_CANCELLED = "verification_cancelled"
    INCOMPLETE_EVIDENCE = "incomplete_evidence"


@dataclass(frozen=True)
class FailureAssessment:
    category: FailureCategory
    failed_checks: tuple[str, ...] = ()


def _check_category(failures: tuple[str, ...]) -> FailureCategory:
    if len(failures) == 2 and set(failures) == {ACCEPTANCE_ID, REGRESSION_ID}:
        return FailureCategory.MULTIPLE_CHECKS
    if failures == (ACCEPTANCE_ID,):
        return FailureCategory.ACCEPTANCE
    if failures == (REGRESSION_ID,):
        return FailureCategory.REGRESSION
    return FailureCategory.INCOMPLETE_EVIDENCE


def classify_failure(report: VerificationReport) -> FailureAssessment:
    """Classify structured grader evidence without reading free-form log details."""
    if report.verdict == "verified":
        return FailureAssessment(FailureCategory.NO_FAILURE)
    stage = report.candidate if report.candidate is not None else report.baseline
    if stage is not None and stage.status == "timed_out":
        return FailureAssessment(FailureCategory.VERIFICATION_TIMEOUT)
    if stage is not None and stage.status == "cancelled":
        return FailureAssessment(FailureCategory.VERIFICATION_CANCELLED)
    if report.candidate is None and report.verdict == "failed":
        return FailureAssessment(FailureCategory.CANDIDATE_REJECTED)
    if report.verdict != "failed" or report.candidate is None or report.candidate.profile != CANDIDATE_PROFILE:
        return FailureAssessment(FailureCategory.INCOMPLETE_EVIDENCE)
    checks = completed_fixture_checks(report.candidate)
    failures = tuple(sorted(test_id for test_id, outcome in (checks or {}).items() if outcome == "failed"))
    if not failures or tuple(sorted(report.candidate.failure_ids)) != failures:
        return FailureAssessment(FailureCategory.INCOMPLETE_EVIDENCE)
    return FailureAssessment(_check_category(failures), failures)


@dataclass(frozen=True)
class RepairFeedback:
    failed_checks: tuple[str, ...]
    remaining_repairs: int

    def model_payload(self) -> dict:
        category = _check_category(self.failed_checks)
        if category == FailureCategory.INCOMPLETE_EVIDENCE:
            raise ValueError("Repair feedback requires approved failed-check IDs.")
        return {
            "category": category.value,
            "failed_checks": self.failed_checks,
            "remaining_repairs": self.remaining_repairs,
        }


StopReason = Literal[
    "repeated_failure", "budget_exhausted", "no_actionable_failure", "evidence_mismatch",
    "candidate_unchanged", "repeated_patch", "candidate_out_of_scope", "repair_rejected",
]


@dataclass(frozen=True)
class DebugReport:
    status: Literal["verified", "unresolved"]
    candidate: PatchCandidate
    verification: VerificationReport | None
    repairs_attempted: int
    stop_reason: StopReason | None = None
    failure_category: FailureCategory | None = None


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
    seen_patches = {candidate.diff_sha256}
    repairs_attempted = 0
    while True:
        report = verify(candidate)
        if (report.base_commit, report.candidate_sha256) != (candidate.base_commit, candidate.diff_sha256):
            return DebugReport("unresolved", candidate, None, repairs_attempted, "evidence_mismatch")
        if report.verdict == "verified":
            return DebugReport("verified", candidate, report, repairs_attempted)

        assessment = classify_failure(report)
        failures = assessment.failed_checks
        if not failures:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "no_actionable_failure",
                               assessment.category)
        if failures in seen:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "repeated_failure",
                               assessment.category)
        remaining = max_repairs - repairs_attempted
        if not remaining:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "budget_exhausted",
                               assessment.category)

        seen.add(failures)
        repairs_attempted += 1
        try:
            revised = repair(candidate, RepairFeedback(failures, remaining))
        except (PatchRejected, InferenceError):
            return DebugReport("unresolved", candidate, report, repairs_attempted, "repair_rejected",
                               assessment.category)
        if (revised.base_commit, revised.path) != (candidate.base_commit, candidate.path):
            return DebugReport("unresolved", candidate, report, repairs_attempted, "candidate_out_of_scope",
                               assessment.category)
        if revised.diff_sha256 == candidate.diff_sha256:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "candidate_unchanged",
                               assessment.category)
        if revised.diff_sha256 in seen_patches:
            return DebugReport("unresolved", candidate, report, repairs_attempted, "repeated_patch", assessment.category)
        seen_patches.add(revised.diff_sha256)
        candidate = revised
