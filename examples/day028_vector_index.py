"""Search a pinned vector index with deterministic or local Ollama embeddings."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day026_code_chunking import VALID, create_chunk_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.embeddings import Embedding
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaEmbeddingClient
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.vector_index import EmbeddingSpace, IndexedChunk, IndexScope, InMemoryVectorIndex


QUERY = "Which function returns the accented letter é?"
FIXTURE_VECTORS = {"tiny": (1, 0), "café": (3, 4), "café.inner": (0, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the local Ollama embedding model")
    parser.add_argument("--limit", type=int, default=3, help="Maximum number of returned matches")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    repo_id = "vector-index-fixture"
    with TemporaryDirectory(prefix="forgemesh-vector-index-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_chunk_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths={VALID})
        with export_snapshot(repo, commit, allowed_paths={VALID}) as snapshot:
            file, = chunk_python_snapshot(repo_id, snapshot, inventory, max_lines=4)

    chunks = file.symbol_chunks
    if args.live:
        instruction = f"Instruct: Given a question, retrieve the Python code that answers it.\nQuery: {QUERY}"
        try:
            query, *vectors = OllamaEmbeddingClient().embed([instruction, *(chunk.text for chunk in chunks)])
        except InferenceError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        query = Embedding("fixture", "v1", (1, 0))
        vectors = [Embedding(query.model, query.model_revision, FIXTURE_VECTORS[chunk.qualified_name]) for chunk in chunks]

    index = InMemoryVectorIndex()
    scope = IndexScope(repo_id, commit, generation=1)
    space = EmbeddingSpace(query.model, query.model_revision, query.dimensions)
    index.publish(scope, space, (IndexedChunk(chunk, embedding) for chunk, embedding in zip(chunks, vectors, strict=True)))
    started = perf_counter()
    matches = index.search(query, scope=scope, limit=args.limit)
    elapsed = perf_counter() - started
    report = {
        "scope": asdict(scope), "embedding_space": asdict(space), "indexed_chunks": len(chunks),
        "query": QUERY, "search_seconds": elapsed,
        "matches": [
            {
                "chunk_id": match.chunk.chunk_id, "path": match.chunk.path, "symbol": match.chunk.qualified_name,
                "start_line": match.chunk.start_line, "end_line": match.chunk.end_line,
                "text_sha256": match.chunk.text_sha256, "score": match.score,
            }
            for match in matches
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
