"""Run the independent statistics grader after a structured recommendation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day056_developer_agent import ScriptedDeveloper, fixture_development_inputs
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.application.workflow.testing import TestRecommendationRejected, verify_with_recommendation
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.inference.contracts import Generation
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import ACCEPTANCE_ID, BASELINE_SOURCE, CANDIDATE_PROFILE, SOURCE_PATH
from forgemesh.vector_index import IndexScope


class ScriptedTester:
    def __init__(self, *, remove_check: bool = False):
        self.remove_check = remove_check

    def generate(self, prompt: str, *, schema: dict) -> Generation:
        recommendation: dict[str, str | list[str]] = {"profile": CANDIDATE_PROFILE}
        if self.remove_check:
            recommendation["remove_checks"] = [ACCEPTANCE_ID]
        return Generation("scripted-tester", json.dumps(recommendation), None, None, 0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "remove-grading-test"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-testing-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        scope = IndexScope("testing-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths={SOURCE_PATH})
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
            plan, evidence = fixture_development_inputs(scope, snapshot, inventory)
            candidate = develop_patch(
                ScriptedDeveloper(), scope, snapshot, plan, evidence, task=TASK, allowed_paths={SOURCE_PATH},
            )
            started = perf_counter()
            try:
                report = verify_with_recommendation(
                    ScriptedTester(remove_check=args.case == "remove-grading-test"),
                    snapshot, candidate, MacOSFixtureExecutor(), task=TASK,
                )
            except TestRecommendationRejected as error:
                result = {"status": "rejected", "error": type(error).__name__, "detail": str(error)}
            else:
                result = {
                    "status": report.verification.verdict,
                    "recommended_profile": report.recommendation.profile.value,
                    "verification": asdict(report.verification),
                }
            elapsed_ms = (perf_counter() - started) * 1000
            source = inspect_repository(repo)
            unchanged = snapshot.read_text(SOURCE_PATH) == BASELINE_SOURCE and source.head == commit and not source.dirty
    print(json.dumps({**result, "source_unchanged": unchanged, "testing_ms": round(elapsed_ms, 3)}, indent=2))
    expected = "verified" if args.case == "normal" else "rejected"
    return 0 if result["status"] == expected and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
