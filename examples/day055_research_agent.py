"""Retrieve pinned source evidence, then pack it into a model context."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day025_dependency_graph import FILES, create_graph_fixture
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.context_packing import pack_context
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope


QUERY = "multiply"
TASK = "Describe the multiply call using the verified source evidence."


class HallucinatedRetriever:
    """Simulate an adapter returning a real chunk with a fabricated citation."""

    def __init__(self, index: BM25Index):
        self.index = index

    def search(self, query: str, *, scope: IndexScope, limit: int):
        first, *remaining = self.index.search(query, scope=scope, limit=limit)
        fabricated = replace(first.chunk, start_line=first.chunk.start_line + 1)
        return (replace(first, chunk=fabricated), *remaining)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "hallucinated"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-research-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        scope = IndexScope("research-fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            files = chunk_python_snapshot(scope.repo_id, snapshot, inventory)
            index = BM25Index(scope, (chunk for file in files for chunk in file.symbol_chunks))
            retriever = HallucinatedRetriever(index) if args.case == "hallucinated" else index
            started = perf_counter()
            try:
                evidence = research(scope, snapshot, retriever, query=QUERY)
            except SnapshotError as error:
                print(json.dumps({
                    "status": "rejected", "error": type(error).__name__, "detail": str(error),
                    "elapsed_ms": round((perf_counter() - started) * 1000, 3),
                }, indent=2))
                return 0 if args.case == "hallucinated" else 1
            research_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            packed = pack_context(
                scope, snapshot, (item.candidate for item in evidence),
                task=TASK, window=1024, output_tokens=128,
            )
            packing_ms = (perf_counter() - started) * 1000
    print(json.dumps({
        "status": packed.status,
        "citations": [asdict(item.citation) for item in evidence],
        "packed_chunks": [item.citation.chunk_id for item in packed.evidence],
        "evidence_tokens": packed.budget.evidence_tokens,
        "research_ms": round(research_ms, 3),
        "packing_ms": round(packing_ms, 3),
    }, indent=2))
    return 0 if args.case == "normal" and packed.status == "packed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
