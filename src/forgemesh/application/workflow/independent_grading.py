"""Strict manifest-checked grading with reproducible evidence fingerprints."""

import hashlib
import json
from dataclasses import asdict, dataclass

from forgemesh.application.patches import PatchCandidate
from forgemesh.application.verification import VerificationReport, verify_fixture_candidate
from forgemesh.executor import SandboxExecutor, grader_manifest_digest
from forgemesh.repository import Snapshot


def evidence_digest(value) -> str:
    encoded = json.dumps(asdict(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class IndependentGrade:
    verification: VerificationReport
    policy_passed: bool
    grader_manifest_sha256: str
    baseline_sha256: str | None
    candidate_report_sha256: str | None
    report_sha256: str


def grade_independently(snapshot: Snapshot, candidate: PatchCandidate, executor: SandboxExecutor) -> IndependentGrade:
    report = verify_fixture_candidate(snapshot, candidate, executor, require_grader_integrity=True)
    expected = grader_manifest_digest()
    policy_passed = all(
        stage is not None and stage.grader_integrity is True and stage.grader_manifest_sha256 == expected
        for stage in (report.baseline, report.candidate)
    )
    return IndependentGrade(
        report, policy_passed, expected,
        evidence_digest(report.baseline) if report.baseline else None,
        evidence_digest(report.candidate) if report.candidate else None,
        evidence_digest(report),
    )
