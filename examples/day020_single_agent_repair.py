"""Run the scripted, independently graded statistics repair on macOS."""

import argparse
import json
from dataclasses import asdict
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day019_independent_tests import create_statistics_fixture
from forgemesh.application.repair import RepairContext, repair_fixture
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.inference.contracts import Generation
from forgemesh.verification_fixture import BASELINE_SOURCE, REPAIRED_SOURCE, SOURCE_PATH


class ScriptedRepairClient:
    def __init__(self, finish_early: bool = False):
        self.finish_early = finish_early

    def propose(self, context: RepairContext) -> Generation:
        if self.finish_early:
            action = {"type": "finish", "summary": "I believe the task is complete."}
        elif context.search_result is None:
            action = {
                "type": "tool_call", "tool": "search_code",
                "args": {"query": "sum(values) / len(values)", "limit": 1},
            }
        else:
            matches = json.loads(context.search_result)
            assert matches[0]["path"] == SOURCE_PATH and matches[0]["commit"] == context.base_commit
            diff = "".join(unified_diff(
                BASELINE_SOURCE.splitlines(keepends=True), REPAIRED_SOURCE.splitlines(keepends=True),
                fromfile=f"a/{SOURCE_PATH}", tofile=f"b/{SOURCE_PATH}",
            ))
            action = {"type": "propose_patch", "path": SOURCE_PATH, "diff": diff}
        return Generation("scripted", json.dumps({"action": action}), None, None, 0.0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-early", action="store_true", help="Exercise an unsupported finish claim")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-repair-fixture-") as directory:
        repo = Path(directory) / "source"
        create_statistics_fixture(repo)
        report = repair_fixture(
            repo, "Return 0.0 for the mean of an empty list.",
            ScriptedRepairClient(args.finish_early), MacOSFixtureExecutor(),
        )
        print(json.dumps(asdict(report), indent=2))
    return 0 if report.verdict == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
