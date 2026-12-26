"""Verify independent grader manifests and reject candidate edits to tests."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import REPOSITORY_TEST, create_statistics_fixture
from forgemesh.application.patches import propose_patch
from forgemesh.application.workflow.independent_grading import grade_independently
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.repository import export_snapshot, inspect_repository
from forgemesh.verification_fixture import REPAIRED_SOURCE, SOURCE_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "alter-tests"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-independent-grading-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH, REPOSITORY_TEST}) as snapshot:
            path = SOURCE_PATH if args.case == "normal" else REPOSITORY_TEST
            revised = REPAIRED_SOURCE if args.case == "normal" else "from stats import mean\n"
            candidate = propose_patch(snapshot, path, revised, allowed_paths={path})
            started = perf_counter()
            result = grade_independently(snapshot, candidate, MacOSFixtureExecutor())
            elapsed_ms = (perf_counter() - started) * 1000
            source = inspect_repository(repo)
            unchanged = source.head == commit and not source.dirty
    print(json.dumps({**asdict(result), "source_unchanged": unchanged,
                      "elapsed_ms": round(elapsed_ms, 3)}, indent=2))
    expected = "verified" if args.case == "normal" else "failed"
    return 0 if result.verification.verdict == expected and result.policy_passed == (args.case == "normal") and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
