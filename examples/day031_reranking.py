"""Benchmark reranking on the top twenty fused candidates of a pinned fixture."""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.errors import InferenceError, InferenceTimeoutError
from forgemesh.inference.reranker import LlamaCppReranker, RERANKER_MODEL
from forgemesh.rank_fusion import reciprocal_rank_fusion
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.reranking import CANDIDATE_LIMIT, rerank_fused
from forgemesh.vector_index import DenseMatch, IndexScope


QUERY = "Which helper tests if an integer is divisible by two?"
TARGET = "is_even"
PATH = "src/number_helpers.py"
DEFINITIONS = (
    ("divide_by_two", "value / 2"),
    ("is_odd", "value % 2 == 1"),
    ("double_integer", "value * 2"),
    ("is_divisible_by_three", "value % 3 == 0"),
    ("is_integer", "isinstance(value, int)"),
    ("square", "value * value"),
    ("sign", "(value > 0) - (value < 0)"),
    ("is_zero", "value == 0"),
    ("round_number", "round(value)"),
    ("absolute", "abs(value)"),
    ("decrement", "value - 1"),
    ("increment", "value + 1"),
    ("is_positive", "value > 0"),
    ("is_negative", "value < 0"),
    ("to_string", "str(value)"),
    ("to_integer", "int(value)"),
    ("is_power_of_two", "value > 0 and value & (value - 1) == 0"),
    ("is_even", "value % 2 == 0"),
    ("cube", "value ** 3"),
    ("clamp_to_byte", "min(255, max(0, value))"),
)


class FixtureReranker:
    def __init__(self, simulate_timeout: bool):
        self.simulate_timeout = simulate_timeout

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        if self.simulate_timeout:
            raise InferenceTimeoutError("Scripted reranker timeout.")
        return tuple(1.0 if document.startswith(f"def {TARGET}(") else 0.0 for document in documents)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Use the loopback llama.cpp reranker")
    mode.add_argument("--simulate-timeout", action="store_true", help="Exercise fallback without a server")
    parser.add_argument("--timeout", type=float, default=10.0, help="Reranking deadline in seconds")
    args = parser.parse_args()
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    repo_id = "reranking-fixture"
    with TemporaryDirectory(prefix="forgemesh-reranker-fixture-") as directory:
        repo = Path(directory) / "source"
        create_fixture(repo)
        source = "\n\n".join(f"def {name}(value):\n    return {expression}" for name, expression in DEFINITIONS)
        (repo / PATH).write_text(source + "\n", encoding="utf-8")
        fixture_git(repo, "add", "--", PATH)
        fixture_git(repo, "commit", "-qm", "Add reranking candidates")
        commit = fixture_git(repo, "rev-parse", "HEAD")
        inventory = inventory_repository(repo, commit, allowed_paths={PATH})
        with export_snapshot(repo, commit, allowed_paths={PATH}) as snapshot:
            file, = chunk_python_snapshot(repo_id, snapshot, inventory)

    scope = IndexScope(repo_id, commit, 1)
    chunks = file.symbol_chunks
    dense = tuple(DenseMatch(chunk, 1 / rank) for rank, chunk in enumerate(chunks, 1))
    lexical = BM25Index(scope, chunks).search(QUERY, scope=scope, limit=CANDIDATE_LIMIT)
    fused = reciprocal_rank_fusion(scope=scope, dense=dense, bm25=lexical, limit=CANDIDATE_LIMIT)
    scorer = LlamaCppReranker() if args.live else FixtureReranker(args.simulate_timeout)
    started = perf_counter()
    try:
        result = asyncio.run(rerank_fused(QUERY, fused, scorer, timeout_seconds=args.timeout))
    except InferenceError as error:
        print(error, file=sys.stderr)
        return 1
    elapsed = perf_counter() - started

    report = {
        "scope": asdict(scope), "query": QUERY, "reranker": RERANKER_MODEL if args.live else "fixture",
        "candidate_count": result.considered, "fallback_reason": result.fallback_reason, "rerank_seconds": elapsed,
        "target_fused_rank": next((i for i, match in enumerate(fused, 1) if match.chunk.qualified_name == TARGET), None),
        "target_final_rank": next((i for i, match in enumerate(result.matches, 1)
                                   if match.fused.chunk.qualified_name == TARGET), None),
        "matches": [
            {
                "chunk_id": match.fused.chunk.chunk_id, "path": match.fused.chunk.path,
                "symbol": match.fused.chunk.qualified_name, "start_line": match.fused.chunk.start_line,
                "end_line": match.fused.chunk.end_line, "text_sha256": match.fused.chunk.text_sha256,
                "fused_rank": match.fused_rank, "fused_score": match.fused.score, "rerank_score": match.rerank_score,
            }
            for match in result.matches
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
