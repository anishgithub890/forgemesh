"""Feed classified grader evidence into a bounded correction and detect patch cycles."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day056_developer_agent import ScriptedDeveloper, fixture_development_inputs
from examples.day058_debug_agent import scripted_failure
from forgemesh.application.patches import PatchCandidate
from forgemesh.application.verification import VerificationReport, verify_fixture_candidate
from forgemesh.application.workflow.debug import RepairFeedback, debug_candidate
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.executor import CheckResult, MacOSFixtureExecutor
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import ACCEPTANCE_ID, BASELINE_SOURCE, REGRESSION_ID, REPAIRED_SOURCE, SOURCE_PATH
from forgemesh.vector_index import IndexScope


def regression_failure(candidate: PatchCandidate) -> VerificationReport:
    report = scripted_failure(candidate)
    stage = replace(
        report.candidate, checks=(CheckResult(ACCEPTANCE_ID, "passed"), CheckResult(REGRESSION_ID, "failed")),
        failure_ids=(REGRESSION_ID,),
    )
    return replace(report, candidate=stage, detail="Scripted regression failure.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "repeated-patch"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-correction-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        scope = IndexScope("correction-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths={SOURCE_PATH})
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
            plan, evidence = fixture_development_inputs(scope, snapshot, inventory)

            def propose(revised: str, task: str) -> PatchCandidate:
                return develop_patch(
                    ScriptedDeveloper(revised_text=revised), scope, snapshot, plan, evidence,
                    task=task, allowed_paths={SOURCE_PATH},
                )

            initial_source = REPAIRED_SOURCE.replace("return 0.0", "return 1.0")
            regression_source = REPAIRED_SOURCE.replace("sum(values) / len(values)", "1.0")
            initial = propose(initial_source, TASK)
            feedback_log = []
            verified_hashes = []

            def verify(candidate: PatchCandidate) -> VerificationReport:
                verified_hashes.append(candidate.diff_sha256)
                if candidate == initial:
                    return scripted_failure(candidate)
                if args.case == "repeated-patch":
                    return regression_failure(candidate)
                return verify_fixture_candidate(snapshot, candidate, MacOSFixtureExecutor())

            def repair(_candidate: PatchCandidate, feedback: RepairFeedback) -> PatchCandidate:
                payload = feedback.model_payload()
                feedback_log.append(payload)
                if args.case == "normal":
                    revised = REPAIRED_SOURCE
                else:
                    revised = regression_source if payload["category"] == "acceptance_failure" else initial_source
                return propose(revised, TASK + "\nIndependent check feedback: " + json.dumps(payload))

            started = perf_counter()
            report = debug_candidate(initial, verify=verify, repair=repair)
            elapsed_ms = (perf_counter() - started) * 1000
            source = inspect_repository(repo)
            unchanged = snapshot.read_text(SOURCE_PATH) == BASELINE_SOURCE and source.head == commit and not source.dirty
    print(json.dumps({
        "status": report.status, "stop_reason": report.stop_reason, "repairs_attempted": report.repairs_attempted,
        "feedback": feedback_log, "verifications": len(verified_hashes),
        "unique_verified_patches": len(set(verified_hashes)), "source_unchanged": unchanged,
        "initial_failure": "scripted", "elapsed_ms": round(elapsed_ms, 3),
    }, indent=2))
    expected = ("verified", None) if args.case == "normal" else ("unresolved", "repeated_patch")
    return 0 if (report.status, report.stop_reason) == expected and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
