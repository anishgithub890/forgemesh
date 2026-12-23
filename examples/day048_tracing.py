"""Stream local JSONL traces from the statistics repair fixture."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day019_independent_tests import create_statistics_fixture
from examples.day020_single_agent_repair import ScriptedRepairClient
from forgemesh.application.repair import repair_fixture
from forgemesh.application.tracing import LocalTracer
from forgemesh.executor import MacOSFixtureExecutor


class CancelledClient:
    def propose(self, context):
        raise KeyboardInterrupt("day048-private-cancellation")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("verified", "cancelled"), default="verified")
    args = parser.parse_args()
    tracer = LocalTracer(sys.stdout)
    client = CancelledClient() if args.case == "cancelled" else ScriptedRepairClient()
    with TemporaryDirectory(prefix="forgemesh-tracing-fixture-") as directory:
        repo = Path(directory) / "source"
        create_statistics_fixture(repo)
        try:
            report = repair_fixture(
                repo, "Return 0.0 for an empty mean. day048-private-goal",
                client, MacOSFixtureExecutor(), tracer=tracer,
            )
        except KeyboardInterrupt:
            return 0 if args.case == "cancelled" and tracer.dropped_spans == 0 else 130
    return 0 if report.verdict == "verified" and tracer.dropped_spans == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
