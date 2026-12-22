"""Pack exact source evidence from a pinned graph retrieval fixture."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day014_repository_snapshot import fixture_git
from examples.day025_dependency_graph import FILES, WORKER, create_graph_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.context_packing import EvidenceCandidate, pack_context
from forgemesh.dependency_graph import build_dependency_graph
from forgemesh.graph_retrieval import expand_symbol_neighbors
from forgemesh.python_ast import index_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable
from forgemesh.vector_index import IndexScope


GIANT = "src/graph_demo/giant.py"
PATHS = FILES.keys() | {GIANT}
TASK = "Explain what run does using evidence from its callers and dependencies."
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "citations"],
}


def create_packing_fixture(repo: Path) -> str:
    create_graph_fixture(repo)
    (repo / GIANT).write_text('def giant():\n    return "' + "é" * 2048 + '"\n', encoding="utf-8")
    fixture_git(repo, "add", "--", GIANT)
    fixture_git(repo, "commit", "-qm", "Add oversized context evidence")
    return fixture_git(repo, "rev-parse", "HEAD")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "tiny", "giant"), default="normal")
    args = parser.parse_args()
    repo_id = "context-packing-fixture"
    with TemporaryDirectory(prefix="forgemesh-context-packing-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_packing_fixture(repo)
        scope = IndexScope(repo_id, commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=PATHS)
        with export_snapshot(repo, commit, allowed_paths=PATHS) as snapshot:
            files = chunk_python_snapshot(repo_id, snapshot, inventory)
            chunks = tuple(chunk for file in files for chunk in file.symbol_chunks)
            if args.case == "giant":
                candidates = [EvidenceCandidate(chunk, 1.0) for chunk in chunks if chunk.path == GIANT]
            else:
                table = SymbolTable(repo_id, index_python_snapshot(snapshot, inventory))
                seed, = table.resolve_exact("run", path=WORKER)
                graph = build_dependency_graph(repo_id, snapshot, inventory, source_root="src")
                neighbors = expand_symbol_neighbors(scope, seed, graph, table, chunks)
                candidates = [EvidenceCandidate(chunk, 1.0) for chunk in chunks
                              if chunk.path == WORKER and chunk.qualified_name == "run"]
                candidates.extend(EvidenceCandidate(match.chunk, 0.8) for match in neighbors)
            started = perf_counter()
            packed = pack_context(
                scope, snapshot, candidates, task=TASK, window=136 if args.case == "tiny" else 1600,
                output_tokens=192, response_schema=SCHEMA, margin_tokens=32,
            )
            elapsed = perf_counter() - started
    report = asdict(packed)
    report["budget"]["remaining_tokens"] = packed.budget.remaining_tokens
    report["scope"] = asdict(scope)
    report["packing_seconds"] = elapsed
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
