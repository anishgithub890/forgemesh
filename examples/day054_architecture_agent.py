"""Map a pinned Python fixture and check claims against static evidence."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day025_dependency_graph import DYNAMIC_TARGET, ENTRY, FILES, WORKER, create_graph_fixture
from forgemesh.application.workflow.architecture import DependencyClaim, map_architecture
from forgemesh.repository import export_snapshot, inventory_repository


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "unsupported"), default="normal")
    args = parser.parse_args()
    target = WORKER if args.case == "normal" else DYNAMIC_TARGET
    claims = (DependencyClaim(ENTRY, target, "import"), DependencyClaim(ENTRY, WORKER, "call"))

    with TemporaryDirectory(prefix="forgemesh-architecture-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            started = perf_counter()
            report = map_architecture(
                "architecture-fixture", snapshot, inventory, focus_path=ENTRY, source_root="src", claims=claims,
            )
            elapsed_ms = round((perf_counter() - started) * 1000, 3)
    print(json.dumps({**asdict(report), "map_elapsed_ms": elapsed_ms}, indent=2))
    expected = "supported" if args.case == "normal" else "uncertain"
    return 0 if tuple(item.status for item in report.assessments) == (expected, "uncertain") else 1


if __name__ == "__main__":
    raise SystemExit(main())
