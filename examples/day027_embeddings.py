"""Embed and compare verified Python chunks using local Ollama."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day026_code_chunking import VALID, create_chunk_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.embeddings import Embedding, cosine_similarity
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaEmbeddingClient
from forgemesh.repository import export_snapshot, inventory_repository


def compare_chunks(query: str) -> dict:
    with TemporaryDirectory(prefix="forgemesh-embedding-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_chunk_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths={VALID})
        with export_snapshot(repo, commit, allowed_paths={VALID}) as snapshot:
            file, = chunk_python_snapshot("embedding-fixture", snapshot, inventory, max_lines=4)

    chunks = file.symbol_chunks
    instruction = f"Instruct: Given a question, retrieve the Python code that answers it.\nQuery: {query}"
    start = perf_counter()
    query_vector, *vectors = OllamaEmbeddingClient().embed([instruction, *(chunk.text for chunk in chunks)])
    elapsed = perf_counter() - start
    matches = [
        {
            "chunk_id": chunk.chunk_id, "path": chunk.path, "symbol": chunk.qualified_name,
            "start_line": chunk.start_line, "end_line": chunk.end_line, "text_sha256": chunk.text_sha256,
            "score": cosine_similarity(query_vector, vector),
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    matches.sort(key=lambda match: (-match["score"], match["chunk_id"]))
    return {
        "commit": commit, "query": query, "model": query_vector.model, "model_revision": query_vector.model_revision,
        "dimensions": query_vector.dimensions, "embedding_seconds": round(elapsed, 3), "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="Which function returns the accented letter é?")
    parser.add_argument("--math-only", action="store_true", help="Run a deterministic check without Ollama")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("--query must contain text")
    if args.math_only:
        left = Embedding("fixture", "v1", (1, 0))
        right = Embedding("fixture", "v1", (3, 4))
        report = {"dimensions": left.dimensions, "cosine": cosine_similarity(left, right)}
    else:
        try:
            report = compare_chunks(args.query)
        except InferenceError as error:
            print(error, file=sys.stderr)
            return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
