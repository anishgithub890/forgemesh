"""Retrieve one-hop dependencies and callers for an exact pinned symbol."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day025_dependency_graph import FILES, WORKER, create_graph_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.dependency_graph import build_dependency_graph
from forgemesh.graph_retrieval import MAX_NEIGHBORS, expand_symbol_neighbors
from forgemesh.python_ast import index_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable
from forgemesh.vector_index import IndexScope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="run", help="Exact lexical name of the seed declaration")
    parser.add_argument("--path", default=WORKER, help="Exact repository-relative path of the seed")
    parser.add_argument("--max-neighbors", type=int, default=MAX_NEIGHBORS)
    args = parser.parse_args()
    if not 1 <= args.max_neighbors <= MAX_NEIGHBORS:
        parser.error(f"--max-neighbors must be between 1 and {MAX_NEIGHBORS}")

    repo_id = "graph-retrieval-fixture"
    with TemporaryDirectory(prefix="forgemesh-graph-retrieval-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            graph = build_dependency_graph(repo_id, snapshot, inventory, source_root="src")
            table = SymbolTable(repo_id, index_python_snapshot(snapshot, inventory))
            files = chunk_python_snapshot(repo_id, snapshot, inventory)

    seeds = table.resolve_exact(args.symbol, path=args.path)
    if len(seeds) != 1:
        parser.error("The seed must identify exactly one declaration in the fixture.")
    seed, = seeds
    scope = IndexScope(repo_id, commit, 1)
    started = perf_counter()
    matches = expand_symbol_neighbors(
        scope, seed, graph, table, (chunk for file in files for chunk in file.symbol_chunks),
        max_neighbors=args.max_neighbors,
    )
    elapsed = perf_counter() - started
    report = {
        "scope": asdict(scope), "seed": asdict(seed), "max_neighbors": args.max_neighbors, "search_seconds": elapsed,
        "matches": [
            {
                "chunk_id": match.chunk.chunk_id, "path": match.chunk.path, "symbol": match.chunk.qualified_name,
                "start_line": match.chunk.start_line, "end_line": match.chunk.end_line,
                "text_sha256": match.chunk.text_sha256, "edge": asdict(match.edge),
            }
            for match in matches
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
