"""Paired retrieval metrics for labeled rankings."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil
from statistics import mean


@dataclass(frozen=True)
class QueryMetrics:
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank: float


def score_ranking(ranking: Iterable[str], relevant: frozenset[str]) -> QueryMetrics:
    if not relevant:
        raise ValueError("Each evaluation query requires at least one relevant chunk.")
    ranked = tuple(dict.fromkeys(ranking))
    rank = next((i for i, chunk_id in enumerate(ranked, 1) if chunk_id in relevant), None)
    return QueryMetrics(
        len(relevant.intersection(ranked[:5])) / len(relevant),
        len(relevant.intersection(ranked[:10])) / len(relevant),
        0.0 if rank is None else 1 / rank,
    )


@dataclass(frozen=True)
class QueryMeasurement:
    metrics: QueryMetrics
    retrieval_ms: float
    selected_tokens: int


@dataclass(frozen=True)
class RetrievalSummary:
    queries: int
    recall_at_5: float
    recall_at_10: float
    mrr: float
    retrieval_p95_ms: float
    mean_selected_tokens: float


def summarize(measurements: Iterable[QueryMeasurement]) -> RetrievalSummary:
    rows = tuple(measurements)
    if not rows:
        raise ValueError("At least one evaluation query is required.")
    latencies = sorted(row.retrieval_ms for row in rows)
    return RetrievalSummary(
        len(rows),
        mean(row.metrics.recall_at_5 for row in rows),
        mean(row.metrics.recall_at_10 for row in rows),
        mean(row.metrics.reciprocal_rank for row in rows),
        latencies[ceil(0.95 * len(rows)) - 1],
        mean(row.selected_tokens for row in rows),
    )


def improves_quality(candidate: RetrievalSummary, baselines: Iterable[RetrievalSummary]) -> bool:
    """Require no regression and an improvement over the best baseline on at least one metric."""
    baseline_rows = tuple(baselines)
    if not baseline_rows:
        raise ValueError("A quality comparison needs a baseline.")
    best = (
        max(row.recall_at_5 for row in baseline_rows),
        max(row.recall_at_10 for row in baseline_rows),
        max(row.mrr for row in baseline_rows),
    )
    measured = (candidate.recall_at_5, candidate.recall_at_10, candidate.mrr)
    return all(new >= old for new, old in zip(measured, best, strict=True)) and measured != best
