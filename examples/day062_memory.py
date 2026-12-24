"""Demonstrate scoped, expiring source observations in local SQLite."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day014_repository_snapshot import fixture_git
from examples.day025_dependency_graph import FILES, WORKER, create_graph_fixture
from examples.day042_rate_limiting import Clock
from examples.day055_research_agent import QUERY
from forgemesh.application.workflow.memory import ObservationStore
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "expiry", "isolation"), default="normal")
    args = parser.parse_args()
    clock = Clock()
    with TemporaryDirectory(prefix="forgemesh-memory-fixture-") as directory:
        root = Path(directory)
        repo = root / "source"
        commit = create_graph_fixture(repo)
        scope = IndexScope("memory-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        database = root / "observations.sqlite"
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            files = chunk_python_snapshot(scope.repo_id, snapshot, inventory)
            index = BM25Index(scope, (chunk for file in files for chunk in file.symbol_chunks))
            evidence, = research(scope, snapshot, index, query=QUERY)
            store = ObservationStore(database, ttl_seconds=5, clock=clock)
            store.remember(scope, snapshot, evidence, origin_run_id="research-fixture-run")
            store = ObservationStore(database, ttl_seconds=5, clock=clock)

            if args.case == "expiry":
                clock.now = 5
            started = perf_counter()
            observations = store.recall(scope, snapshot)
            recall_ms = (perf_counter() - started) * 1000
            report = {
                "observations": [asdict(item) for item in observations],
                "count": len(observations), "recall_ms": round(recall_ms, 3),
            }
            if args.case == "isolation":
                other = replace(scope, repo_id="another-repository")
                report["other_repo_count"] = len(store.recall(other, snapshot))
                (repo / WORKER).write_text("def run():\n    return 0\n", encoding="utf-8")
                fixture_git(repo, "add", "--", WORKER)
                fixture_git(repo, "commit", "-qm", "Change fixture implementation")
                new_commit = fixture_git(repo, "rev-parse", "HEAD")
                with export_snapshot(repo, new_commit, allowed_paths=FILES) as new_snapshot:
                    report["new_revision_count"] = len(store.recall(replace(scope, commit=new_commit), new_snapshot))
    print(json.dumps(report, indent=2))
    if args.case == "isolation":
        return 0 if report["count"] == 1 and report["other_repo_count"] == report["new_revision_count"] == 0 else 1
    return 0 if report["count"] == (0 if args.case == "expiry" else 1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
