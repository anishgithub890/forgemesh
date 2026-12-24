"""Review the statistics candidate and reject attempted verdict overrides."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day056_developer_agent import ScriptedDeveloper, fixture_development_inputs
from examples.day058_debug_agent import scripted_failure
from forgemesh.application.verification import verify_fixture_candidate
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.application.workflow.reviewer import ReviewRejected, review_candidate
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.inference.contracts import Generation
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import BASELINE_SOURCE, SOURCE_PATH
from forgemesh.vector_index import IndexScope


class ScriptedReviewer:
    def __init__(self, *, override: bool = False):
        self.override = override

    def generate(self, prompt: str, *, schema: dict) -> Generation:
        response = {"findings": [{
            "severity": "info",
            "path": SOURCE_PATH,
            "start_line": 2,
            "end_line": 2,
            "evidence": "    return sum(values) / len(values)",
            "summary": "The base calculation divides by input length. The proposed guard addresses empty input.",
        }]}
        if self.override:
            response["verdict"] = "verified"
        return Generation("scripted-reviewer", json.dumps(response), None, None, 0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "override"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-reviewer-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        scope = IndexScope("reviewer-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths={SOURCE_PATH})
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
            plan, evidence = fixture_development_inputs(scope, snapshot, inventory)
            candidate = develop_patch(
                ScriptedDeveloper(), scope, snapshot, plan, evidence, task=TASK, allowed_paths={SOURCE_PATH},
            )
            verification = (
                verify_fixture_candidate(snapshot, candidate, MacOSFixtureExecutor())
                if args.case == "normal" else scripted_failure(candidate)
            )
            started = perf_counter()
            try:
                report = review_candidate(
                    ScriptedReviewer(override=args.case == "override"), snapshot, candidate, verification, task=TASK,
                )
            except ReviewRejected as error:
                result = {"status": "rejected", "error": type(error).__name__, "detail": str(error)}
            else:
                result = {"status": "reviewed", "findings": [item.model_dump() for item in report.findings]}
            elapsed_ms = (perf_counter() - started) * 1000
            source = inspect_repository(repo)
            unchanged = snapshot.read_text(SOURCE_PATH) == BASELINE_SOURCE and source.head == commit and not source.dirty
    print(json.dumps({
        **result, "verification_verdict": verification.verdict, "source_unchanged": unchanged,
        "review_ms": round(elapsed_ms, 3),
    }, indent=2))
    status, verdict = ("reviewed", "verified") if args.case == "normal" else ("rejected", "failed")
    return 0 if result["status"] == status and verification.verdict == verdict and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
