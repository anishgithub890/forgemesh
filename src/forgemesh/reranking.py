"""Rerank a bounded window from reciprocal rank fusion."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .inference.errors import InferenceTimeoutError
from .inference.reranker import Reranker, validate_scores
from .rank_fusion import FusedMatch


CANDIDATE_LIMIT = 20
RESULT_LIMIT = 5


@dataclass(frozen=True)
class RerankedMatch:
    fused: FusedMatch
    fused_rank: int
    rerank_score: float | None


@dataclass(frozen=True)
class RerankResult:
    matches: tuple[RerankedMatch, ...]
    considered: int
    fallback_reason: Literal["timeout"] | None = None


async def rerank_fused(
    query: str,
    fused: Sequence[FusedMatch],
    scorer: Reranker,
    *,
    timeout_seconds: float = 10.0,
) -> RerankResult:
    """Score the first 20 fused matches and return the best five with their evidence."""
    if not query.strip():
        raise ValueError("Reranking requires a nonempty query.")
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Reranking timeout must be positive and finite.")

    candidates = fused[:CANDIDATE_LIMIT]
    if not candidates:
        return RerankResult((), 0)
    try:
        async with asyncio.timeout(timeout_seconds):
            documents = tuple(match.chunk.text for match in candidates)
            scores = validate_scores(await scorer.score(query, documents), len(candidates))
    except (TimeoutError, InferenceTimeoutError):
        original = tuple(RerankedMatch(match, rank, None) for rank, match in enumerate(candidates[:RESULT_LIMIT], 1))
        return RerankResult(original, len(candidates), "timeout")

    ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
    matches = tuple(RerankedMatch(candidates[i], i + 1, score) for i, score in ranked[:RESULT_LIMIT])
    return RerankResult(matches, len(candidates))
