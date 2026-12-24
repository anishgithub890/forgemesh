"""Measure bounded parallel retrieval and cancellation on a pinned fixture."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day025_dependency_graph import FILES, create_graph_fixture
from forgemesh.application.workflow.parallel_reads import ParallelReadDeadlineExceeded, ReadBranch, parallel_research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.source_evidence import EvidenceCandidate
from forgemesh.vector_index import IndexScope


class ReadFixture:
    def __init__(self, index: BM25Index, delay: float):
        self.index = index
        self.delay = delay
        self.active = 0
        self.peak_active = 0
        self.started = 0
        self.cancelled = 0

    def branch(self, query: str) -> ReadBranch:
        async def retrieve(scope: IndexScope, limit: int) -> tuple[EvidenceCandidate, ...]:
            self.started += 1
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            try:
                await asyncio.sleep(self.delay)
                matches = self.index.search(query, scope=scope, limit=limit)
                return tuple(EvidenceCandidate(match.chunk, match.score) for match in matches)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            finally:
                self.active -= 1

        return ReadBranch(query, retrieve)


async def demo(case: str) -> dict:
    with TemporaryDirectory(prefix="forgemesh-parallel-read-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        scope = IndexScope("parallel-read-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            files = chunk_python_snapshot(scope.repo_id, snapshot, inventory)
            index = BM25Index(scope, (chunk for file in files for chunk in file.symbol_chunks))
            fixture = ReadFixture(index, 0.2 if case == "deadline" else 0.02)
            branches = [fixture.branch(query) for query in ("multiply", "scale", "register", "start")]
            started = perf_counter()
            try:
                results = await parallel_research(
                    scope, snapshot, branches, max_concurrency=1 if case == "serial" else 2,
                    timeout_seconds=0.05 if case == "deadline" else 2,
                )
            except ParallelReadDeadlineExceeded:
                report = {"status": "deadline_exceeded", "results": []}
            else:
                report = {"status": "completed", "results": [
                    {
                        "branch": result.name,
                        "citations": [item.citation.path for item in result.evidence],
                    }
                    for result in results
                ]}
            elapsed_ms = (perf_counter() - started) * 1000
    return {
        **report, "started": fixture.started, "peak_active": fixture.peak_active,
        "cancelled": fixture.cancelled, "active_after": fixture.active, "elapsed_ms": round(elapsed_ms, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("parallel", "serial", "deadline"), default="parallel")
    args = parser.parse_args()
    report = asyncio.run(demo(args.case))
    print(json.dumps(report, indent=2))
    if args.case == "deadline":
        return 0 if report["status"] == "deadline_exceeded" and report["cancelled"] == 2 and report["active_after"] == 0 else 1
    return 0 if report["status"] == "completed" and len(report["results"]) == 4 and report["active_after"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
