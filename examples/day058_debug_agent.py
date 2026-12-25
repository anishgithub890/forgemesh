"""Repair a scripted test failure or stop when the same checks fail again."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day056_developer_agent import ScriptedDeveloper, fixture_development_inputs
from forgemesh.application.patches import PatchCandidate
from forgemesh.application.verification import StageEvidence, VerificationReport, verify_fixture_candidate
from forgemesh.application.workflow.debug import RepairFeedback, debug_candidate
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.executor import CheckResult, MacOSFixtureExecutor
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import (
    ACCEPTANCE_ID, BASELINE_SOURCE, CANDIDATE_PROFILE, REGRESSION_ID, REPAIRED_SOURCE, SOURCE_PATH,
)
from forgemesh.vector_index import IndexScope


def scripted_failure(candidate: PatchCandidate) -> VerificationReport:
    stage = StageEvidence(
        CANDIDATE_PROFILE, "failed", 1,
        (CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed")),
        (ACCEPTANCE_ID,), 0, sha256(b"scripted failure").hexdigest(), False,
    )
    return VerificationReport(
        candidate.base_commit, candidate.diff_sha256, candidate=stage, verdict="failed",
        detail="Scripted empty-input failure.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "repeated"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-debug-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        scope = IndexScope("debug-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths={SOURCE_PATH})
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
            plan, evidence = fixture_development_inputs(scope, snapshot, inventory)

            def propose(source: str, task: str) -> PatchCandidate:
                return develop_patch(
                    ScriptedDeveloper(revised_text=source), scope, snapshot, plan, evidence,
                    task=task, allowed_paths={SOURCE_PATH},
                )

            initial = propose(REPAIRED_SOURCE.replace("return 0.0", "return 1.0"), TASK)
            feedback_log: list[RepairFeedback] = []

            def verify(candidate: PatchCandidate) -> VerificationReport:
                if candidate == initial or args.case == "repeated":
                    return scripted_failure(candidate)
                return verify_fixture_candidate(snapshot, candidate, MacOSFixtureExecutor())

            def repair(_candidate: PatchCandidate, feedback: RepairFeedback) -> PatchCandidate:
                feedback_log.append(feedback)
                task = TASK + "\nIndependent check feedback: " + json.dumps(feedback.model_payload())
                new_source = REPAIRED_SOURCE if args.case == "normal" else REPAIRED_SOURCE.replace(
                    "return 0.0", "return -1.0",
                )
                return propose(new_source, task)

            started = perf_counter()
            report = debug_candidate(initial, verify=verify, repair=repair)
            elapsed_ms = (perf_counter() - started) * 1000
            source = inspect_repository(repo)
            unchanged = snapshot.read_text(SOURCE_PATH) == BASELINE_SOURCE and source.head == commit and not source.dirty
    print(json.dumps({
        "status": report.status,
        "stop_reason": report.stop_reason,
        "repairs_attempted": report.repairs_attempted,
        "feedback": [asdict(item) for item in feedback_log],
        "initial_failure": "scripted",
        "final_verdict": report.verification.verdict if report.verification else None,
        "candidate_changed": report.candidate.diff_sha256 != initial.diff_sha256,
        "source_unchanged": unchanged,
        "elapsed_ms": round(elapsed_ms, 3),
    }, indent=2))
    expected = ("verified", None) if args.case == "normal" else ("unresolved", "repeated_failure")
    return 0 if (report.status, report.stop_reason) == expected and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
