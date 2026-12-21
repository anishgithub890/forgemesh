"""Compare isolated baseline and candidate tests on the statistics fixture."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.application.patches import propose_patch
from forgemesh.application.verification import verify_fixture_candidate
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.repository import export_snapshot, inspect_repository
from forgemesh.verification_fixture import BASELINE_SOURCE, REPAIRED_SOURCE, SOURCE_PATH


REPOSITORY_TEST = "tests/test_stats.py"


def create_statistics_fixture(repo: Path) -> str:
    create_fixture(repo)
    (repo / SOURCE_PATH).write_text(BASELINE_SOURCE, encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / REPOSITORY_TEST).write_text(
        "from stats import mean\n\ndef test_existing_mean():\n    assert mean([1, 3]) == 2\n", encoding="utf-8",
    )
    fixture_git(repo, "add", "--", SOURCE_PATH, REPOSITORY_TEST)
    fixture_git(repo, "commit", "-qm", "Create independent verification fixture")
    return inspect_repository(repo).head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--delete-test", action="store_true", help="Propose removing the repository test")
    mode.add_argument("--candidate-timeout", action="store_true", help="Exercise missing candidate evidence")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="forgemesh-verification-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH, REPOSITORY_TEST}) as snapshot:
            path = REPOSITORY_TEST if args.delete_test else SOURCE_PATH
            text = "from stats import mean\n" if args.delete_test else REPAIRED_SOURCE
            candidate = propose_patch(snapshot, path, text, allowed_paths={path})
            report = verify_fixture_candidate(
                snapshot, candidate, MacOSFixtureExecutor(),
                candidate_timeout_seconds=0.01 if args.candidate_timeout else 10.0,
            )
        print(json.dumps(asdict(report), indent=2))
    return 0 if report.verdict == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
