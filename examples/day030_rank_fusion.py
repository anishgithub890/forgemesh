"""Fuse dense, BM25, and exact symbol results for the same pinned Python chunks."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day026_code_chunking import VALID, create_chunk_fixture
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.embeddings import Embedding
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaEmbeddingClient
from forgemesh.python_ast import index_python_snapshot
from forgemesh.rank_fusion import reciprocal_rank_fusion
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable
from forgemesh.vector_index import EmbeddingSpace, IndexedChunk, IndexScope, InMemoryVectorIndex


QUERY = "café.inner"
FIXTURE_VECTORS = {"tiny": (1, 0), "café.inner": (3, 4), "café": (0, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use Ollama for the dense channel")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of fused matches")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    repo_id = "rank-fusion-fixture"
    with TemporaryDirectory(prefix="forgemesh-fusion-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_chunk_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths={VALID})
        with export_snapshot(repo, commit, allowed_paths={VALID}) as snapshot:
            file, = chunk_python_snapshot(repo_id, snapshot, inventory, max_lines=4)
            table = SymbolTable(repo_id, index_python_snapshot(snapshot, inventory))

    chunks = file.symbol_chunks
    if args.live:
        instruction = f"Instruct: Find the Python declaration with this qualified name.\nQuery: {QUERY}"
        try:
            query, *vectors = OllamaEmbeddingClient().embed([instruction, *(chunk.text for chunk in chunks)])
        except InferenceError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        query = Embedding("fixture", "v1", (1, 0))
        vectors = [Embedding(query.model, query.model_revision, FIXTURE_VECTORS[chunk.qualified_name]) for chunk in chunks]

    scope = IndexScope(repo_id, commit, generation=1)
    index = InMemoryVectorIndex()
    space = EmbeddingSpace(query.model, query.model_revision, query.dimensions)
    entries = (IndexedChunk(chunk, embedding) for chunk, embedding in zip(chunks, vectors, strict=True))
    index.publish(scope, space, entries)
    dense = index.search(query, scope=scope)
    lexical = BM25Index(scope, chunks).search(QUERY, scope=scope)
    symbol_paths = {record.key.path for record in table.resolve_exact(QUERY)}
    symbols = tuple(chunk for chunk in chunks if chunk.qualified_name == QUERY and chunk.path in symbol_paths)

    started = perf_counter()
    matches = reciprocal_rank_fusion(scope=scope, dense=dense, bm25=lexical, symbols=symbols, limit=args.limit)
    elapsed = perf_counter() - started
    report = {
        "scope": asdict(scope), "query": QUERY, "embedding_space": asdict(space), "fusion_seconds": elapsed,
        "channel_counts": {"dense": len(dense), "bm25": len(lexical), "symbol": len(symbols)},
        "matches": [
            {
                "chunk_id": match.chunk.chunk_id, "path": match.chunk.path, "symbol": match.chunk.qualified_name,
                "start_line": match.chunk.start_line, "end_line": match.chunk.end_line,
                "text_sha256": match.chunk.text_sha256, "score": match.score,
                "ranks": {rank.channel: rank.rank for rank in match.ranks},
            }
            for match in matches
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
