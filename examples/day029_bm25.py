"""Compare lexical ranking of pinned code chunks with BM25S."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import bm25s

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.bm25 import B, K1, BM25Index, tokenize_code
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope


PATH = "src/http_helpers.py"
SOURCE = """\
def readHTTPResponse(value):
    return value

def read_http_response(value):
    return value

def parse_payload(payload):
    return payload

def repeat_retry():
    return retry_request() + retry_request()

def call_retry():
    return retry_request()
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="readHTTPResponse")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    repo_id = "bm25-fixture"
    with TemporaryDirectory(prefix="forgemesh-bm25-fixture-") as directory:
        repo = Path(directory) / "source"
        create_fixture(repo)
        (repo / PATH).write_text(SOURCE, encoding="utf-8")
        fixture_git(repo, "add", "--", PATH)
        fixture_git(repo, "commit", "-qm", "Add lexical search fixture")
        commit = fixture_git(repo, "rev-parse", "HEAD")
        inventory = inventory_repository(repo, commit, allowed_paths={PATH})
        with export_snapshot(repo, commit, allowed_paths={PATH}) as snapshot:
            file, = chunk_python_snapshot(repo_id, snapshot, inventory)

    chunks = file.symbol_chunks
    scope = IndexScope(repo_id, commit, generation=1)
    index = BM25Index(scope, chunks)
    started = perf_counter()
    all_matches = index.search(args.query, scope=scope, limit=len(chunks))
    elapsed = perf_counter() - started

    tokens = list(dict.fromkeys(tokenize_code(args.query)))
    reference = bm25s.BM25(method="lucene", k1=K1, b=B)
    reference.index([list(tokenize_code(chunk.text)) for chunk in chunks], show_progress=False)
    reference_scores = reference.get_scores(tokens) if tokens else [0.0] * len(chunks)
    scores = {chunk.chunk_id: float(score) for chunk, score in zip(chunks, reference_scores, strict=True)}
    reference_ranking = sorted((key for key in scores if scores[key] > 0), key=lambda key: (-scores[key], key))
    own_scores = {match.chunk.chunk_id: match.score for match in all_matches}
    report = {
        "scope": asdict(scope), "query": args.query, "query_tokens": tokens, "indexed_chunks": len(chunks),
        "search_seconds": elapsed,
        "matches": [
            {
                "chunk_id": match.chunk.chunk_id, "path": match.chunk.path, "symbol": match.chunk.qualified_name,
                "start_line": match.chunk.start_line, "end_line": match.chunk.end_line,
                "text_sha256": match.chunk.text_sha256, "score": match.score,
                "bm25s_score": scores[match.chunk.chunk_id],
            }
            for match in all_matches[:args.limit]
        ],
        "rankings_agree": list(own_scores) == reference_ranking,
        "max_score_difference": max(abs(own_scores.get(key, 0.0) - score) for key, score in scores.items()),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
