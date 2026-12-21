"""Combine scoped dense, lexical, and symbol ranks using reciprocal rank fusion."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from math import fsum
from typing import Literal

from .bm25 import LexicalMatch
from .code_chunking import CodeChunk
from .vector_index import DenseMatch, IndexScope, IndexScopeError


Channel = Literal["dense", "bm25", "symbol"]


@dataclass(frozen=True)
class ChannelRank:
    channel: Channel
    rank: int


@dataclass(frozen=True)
class FusedMatch:
    chunk: CodeChunk
    score: float
    ranks: tuple[ChannelRank, ...]


def reciprocal_rank_fusion(
    *,
    scope: IndexScope,
    dense: Iterable[DenseMatch] = (),
    bm25: Iterable[LexicalMatch] = (),
    symbols: Iterable[CodeChunk] = (),
    k: int = 60,
    limit: int = 5,
) -> tuple[FusedMatch, ...]:
    """Fuse 1-based positions, keeping only the first occurrence within each channel."""
    if type(k) is not int or k < 0:
        raise ValueError("The rank constant must be a nonnegative integer.")
    if type(limit) is not int or limit < 1:
        raise ValueError("The fusion limit must be a positive integer.")

    channels: tuple[tuple[Channel, Iterable[CodeChunk]], ...] = (
        ("dense", (match.chunk for match in dense)),
        ("bm25", (match.chunk for match in bm25)),
        ("symbol", symbols),
    )
    chunks: dict[str, CodeChunk] = {}
    ranks: dict[str, list[ChannelRank]] = defaultdict(list)
    for channel, results in channels:
        seen = set()
        for rank, chunk in enumerate(results, start=1):
            if (chunk.repo_id, chunk.commit) != (scope.repo_id, scope.commit):
                raise IndexScopeError("A ranked chunk does not match the fusion repository and commit.")
            original = chunks.setdefault(chunk.chunk_id, chunk)
            if original is not chunk and _source(original) != _source(chunk):
                raise ValueError("Conflicting source evidence for the same chunk ID.")
            if chunk.chunk_id not in seen:
                ranks[chunk.chunk_id].append(ChannelRank(channel, rank))
                seen.add(chunk.chunk_id)

    matches = (
        FusedMatch(chunks[key], fsum(1 / (k + hit.rank) for hit in hits), tuple(hits))
        for key, hits in ranks.items()
    )
    return tuple(nsmallest(limit, matches, key=lambda match: (-match.score, match.chunk.chunk_id)))


def _source(chunk: CodeChunk) -> tuple[str, int, int, int, int, str, str]:
    return (
        chunk.path, chunk.start_byte, chunk.end_byte, chunk.start_line, chunk.end_line,
        chunk.text_sha256, chunk.text,
    )
