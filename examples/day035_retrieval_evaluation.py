"""Run the EXP-002 retrieval ablation on labeled, pinned source chunks."""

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

from examples.day014_repository_snapshot import fixture_git
from examples.day025_dependency_graph import DYNAMIC_TARGET, ENTRY, FILES, UTILITY, WORKER, create_graph_fixture
from forgemesh.bm25 import BM25Index, tokenize_code
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.context_packing import EvidenceCandidate, pack_context
from forgemesh.dependency_graph import build_dependency_graph
from forgemesh.graph_retrieval import expand_symbol_neighbors
from forgemesh.inference.embeddings import Embedding
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaEmbeddingClient
from forgemesh.inference.reranker import LlamaCppReranker, RERANKER_MODEL
from forgemesh.python_ast import index_python_snapshot
from forgemesh.rank_fusion import FusedMatch, reciprocal_rank_fusion
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.reranking import rerank_fused
from forgemesh.retrieval_evaluation import QueryMeasurement, improves_quality, score_ranking, summarize
from forgemesh.symbol_table import SymbolTable
from forgemesh.vector_index import EmbeddingSpace, IndexedChunk, IndexScope, InMemoryVectorIndex


HELPERS = "src/graph_demo/helpers.py"
SOURCES = (
    ("normalize_email", "value.strip().casefold()"),
    ("trim_whitespace", "value.strip()"),
    ("count_words", "len(value.split())"),
    ("median", "sorted(value)[len(value) // 2]"),
    ("is_even", "value % 2 == 0"),
    ("join_lines", "'\\n'.join(value)"),
    ("round_value", "round(value)"),
    ("clamp_to_byte", "min(255, max(0, value))"),
)
HELD_OUT = (
    ("plugin", "load_plugin", ((ENTRY, "load_plugin"),)),
    ("scale", "which helper multiplies a number by two?", ((UTILITY, "scale"),)),
    ("email", "normalize_email", ((HELPERS, "normalize_email"),)),
    ("trim", "remove surrounding blank space", ((HELPERS, "trim_whitespace"),)),
    ("run", "run", ((WORKER, "run"), (UTILITY, "scale"))),
    ("start", "start", ((ENTRY, "start"), (WORKER, "run"))),
    ("median", "middle value in an ordered collection", ((HELPERS, "median"),)),
)
DEVELOPMENT = (
    ("register", "register", ((DYNAMIC_TARGET, "register"),)),
    ("word_count", "count_words", ((HELPERS, "count_words"),)),
)
BASELINES = ("substring", "bm25", "dense")
HYBRIDS = ("rrf", "rrf_graph", "rrf_graph_rerank")


class FixtureEmbedder:
    def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        vectors = []
        for text in texts:
            values = [0] * 128
            for token in tokenize_code(text):
                bucket = sum(i * ord(char) for i, char in enumerate(token, 1)) % 127
                values[bucket] += 1
            values[-1] = 1
            vectors.append(Embedding("fixture-token-buckets", "v1", tuple(values)))
        return tuple(vectors)


class FixtureReranker:
    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        terms = set(tokenize_code(query))
        return tuple(len(terms.intersection(tokenize_code(document))) / max(1, len(terms))
                     for document in documents)


def timed(call, *args, **kwargs):
    start = perf_counter()
    result = call(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def merge(*rankings):
    return tuple({chunk.chunk_id: chunk for ranking in rankings for chunk in ranking}.values())


def evaluate(scope, snapshot, inventory, args):
    files, chunk_ms = timed(chunk_python_snapshot, scope.repo_id, snapshot, inventory)
    chunks = tuple(chunk for file in files for chunk in file.symbol_chunks if chunk.kind == "symbol")
    lexical, lexical_ms = timed(BM25Index, scope, chunks)
    table, symbol_ms = timed(lambda: SymbolTable(scope.repo_id, index_python_snapshot(snapshot, inventory)))
    graph, graph_ms = timed(build_dependency_graph, scope.repo_id, snapshot, inventory, source_root="src")
    embedder = OllamaEmbeddingClient() if args.live else FixtureEmbedder()
    reranker = LlamaCppReranker() if args.live else FixtureReranker()
    vectors, embedding_ms = timed(embedder.embed, tuple(chunk.text for chunk in chunks))
    embedding = vectors[0]
    space = EmbeddingSpace(embedding.model, embedding.model_revision, embedding.dimensions)
    dense_index = InMemoryVectorIndex()
    _, publish_ms = timed(dense_index.publish, scope, space, (
        IndexedChunk(chunk, vec) for chunk, vec in zip(chunks, vectors, strict=True)
    ))
    by_symbol = {(chunk.path, chunk.qualified_name): chunk for chunk in chunks}
    measurements = {condition: [] for condition in (*BASELINES, *HYBRIDS)}
    queries = []
    for query_id, query, labels in HELD_OUT if args.split == "held-out" else DEVELOPMENT:
        relevant = frozenset(by_symbol[label].chunk_id for label in labels)
        rankings, latencies, scores, fallback = retrieve(
            scope, query, chunks, by_symbol, lexical, table, graph, embedder, dense_index, reranker,
            live=args.live, inject_noise=args.inject_noise and query_id == "email",
        )
        row = {"query_id": query_id, "query": query, "relevant": sorted(relevant), "channel_top": scores,
               "reranker_fallback": fallback, "conditions": {}}
        for condition, ranking in rankings.items():
            ranking = ranking[:10]
            metrics = score_ranking((chunk.chunk_id for chunk in ranking), relevant)
            packed = pack_context(
                scope, snapshot, (EvidenceCandidate(chunk, 1 / rank) for rank, chunk in enumerate(ranking, 1)),
                task=query, window=3072, output_tokens=256, margin_tokens=32,
            )
            tokens = packed.budget.evidence_tokens
            measure = QueryMeasurement(metrics, latencies[condition], tokens)
            measurements[condition].append(measure)
            row["conditions"][condition] = {
                **asdict(measure), "ranked_symbols": [chunk.qualified_name for chunk in ranking],
                "citations": [asdict(item.citation) for item in packed.evidence],
            }
        queries.append(row)

    summaries = {condition: summarize(rows) for condition, rows in measurements.items()}
    gains = [name for name in HYBRIDS if improves_quality(summaries[name], (summaries[b] for b in BASELINES))]
    qualified = [
        name for name in gains
        if args.p95_budget_ms is not None and summaries[name].retrieval_p95_ms <= args.p95_budget_ms
        and (name != "rrf_graph_rerank" or not any(row["reranker_fallback"] for row in queries))
    ]
    return {
        "scope": asdict(scope), "mode": "live" if args.live else "offline_fixture", "split": args.split,
        "noise_injected": args.inject_noise, "chunks": len(chunks), "embedding_space": asdict(space),
        "reranker": RERANKER_MODEL if args.live else "fixture-token-overlap",
        "index_ms": {"chunking": chunk_ms, "bm25": lexical_ms, "symbol": symbol_ms, "graph": graph_ms,
                     "document_embedding": embedding_ms, "vector_publish": publish_ms},
        "summary": {condition: asdict(summary) for condition, summary in summaries.items()},
        "gate": {"decision": "eligible_for_review" if args.live and args.split == "held-out"
                 and not args.inject_noise and qualified else "defer",
                 "quality_improvements": gains, "p95_budget_ms": args.p95_budget_ms,
                 "within_budget": qualified},
        "patch_success": None, "queries": queries,
    }


def retrieve(scope, query, chunks, by_symbol, lexical, table, graph, embedder, dense_index, reranker, *, live, inject_noise):
    substring, substring_ms = timed(lambda: tuple(chunk for chunk in chunks if query.casefold() in chunk.text.casefold()))
    bm25, bm25_ms = timed(lexical.search, query, scope=scope, limit=20)
    instruction = f"Instruct: Retrieve the Python source that answers the query.\nQuery: {query}" if live else query
    (vector,), query_ms = timed(embedder.embed, (instruction,))
    dense, dense_ms = timed(dense_index.search, vector, scope=scope, limit=20)
    if inject_noise:
        decoy = by_symbol[HELPERS, "clamp_to_byte"]
        dense = tuple(sorted(dense, key=lambda hit: hit.chunk != decoy))

    started = perf_counter()
    symbol_hits = table.resolve_exact(query)
    symbols = tuple(by_symbol[key] for hit in symbol_hits
                    if (key := (hit.key.path, hit.declaration.qualified_name)) in by_symbol)
    fused = reciprocal_rank_fusion(scope=scope, dense=dense, bm25=bm25, symbols=symbols, limit=20)
    fused_chunks = tuple(hit.chunk for hit in fused)
    fusion_ms = query_ms + dense_ms + bm25_ms + (perf_counter() - started) * 1000

    started = perf_counter()
    expanded = fused_chunks
    if fused_chunks:
        head = fused_chunks[0]
        seeds = table.resolve_exact(head.qualified_name, path=head.path)
        if len(seeds) == 1:
            neighbors = expand_symbol_neighbors(scope, seeds[0], graph, table, chunks)
            expanded = merge((head,), (hit.chunk for hit in neighbors), fused_chunks)[:20]
    expansion_ms = fusion_ms + (perf_counter() - started) * 1000

    started = perf_counter()
    evidence = {hit.chunk.chunk_id: hit for hit in fused}
    candidates = tuple(evidence.get(chunk.chunk_id, FusedMatch(chunk, 0.0, ())) for chunk in expanded)
    reranked = asyncio.run(rerank_fused(query, candidates, reranker))
    final = merge((hit.fused.chunk for hit in reranked.matches), expanded)
    rerank_ms = expansion_ms + (perf_counter() - started) * 1000
    rankings = dict(zip((*BASELINES, *HYBRIDS), (
        substring, tuple(hit.chunk for hit in bm25), tuple(hit.chunk for hit in dense), fused_chunks, expanded, final,
    ), strict=True))
    latencies = dict(zip(rankings, (substring_ms, bm25_ms, query_ms + dense_ms, fusion_ms, expansion_ms, rerank_ms), strict=True))
    channel_top = {
        name: [{"symbol": hit.chunk.qualified_name, "score": hit.score} for hit in hits[:3]]
        for name, hits in (("dense", dense), ("bm25", bm25), ("rrf", fused))
    }
    return rankings, latencies, channel_top, reranked.fallback_reason


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use local Ollama embeddings and the loopback llama.cpp reranker")
    parser.add_argument("--split", choices=("held-out", "development"), default="held-out")
    parser.add_argument("--inject-noise", action="store_true", help="Put an irrelevant chunk first in one dense result list")
    parser.add_argument("--p95-budget-ms", type=float, help="Optional acceptance ceiling for retrieval P95")
    args = parser.parse_args()
    if args.p95_budget_ms is not None and (not isfinite(args.p95_budget_ms) or args.p95_budget_ms <= 0):
        parser.error("--p95-budget-ms must be positive and finite")
    if args.inject_noise and args.split != "held-out":
        parser.error("--inject-noise requires the held-out split")
    with TemporaryDirectory(prefix="forgemesh-retrieval-evaluation-") as directory:
        repo = Path(directory) / "source"
        create_graph_fixture(repo)
        (repo / HELPERS).write_text("\n\n".join(
            f"def {name}(value):\n    return {expression}" for name, expression in SOURCES
        ) + "\n", encoding="utf-8")
        fixture_git(repo, "add", "--", HELPERS)
        fixture_git(repo, "commit", "-qm", "Pin retrieval evaluation corpus")
        scope = IndexScope("retrieval-evaluation", fixture_git(repo, "rev-parse", "HEAD"), 1)
        paths = FILES.keys() | {HELPERS}
        inventory = inventory_repository(repo, scope.commit, allowed_paths=paths)
        with export_snapshot(repo, scope.commit, allowed_paths=paths) as snapshot:
            try:
                report = evaluate(scope, snapshot, inventory, args)
            except InferenceError as error:
                print(error, file=sys.stderr)
                return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
