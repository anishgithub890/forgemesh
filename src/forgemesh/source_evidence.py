"""Validate retrieved citations against the exact bytes of pinned source."""

import hashlib
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from .code_chunking import CodeChunk, chunk_identity, source_line_offsets
from .repository import Snapshot, SnapshotError
from .vector_index import IndexScope


@dataclass(frozen=True)
class EvidenceCandidate:
    chunk: CodeChunk
    relevance: float


@dataclass(frozen=True)
class SourceCitation:
    chunk_id: str
    repo_id: str
    commit: str
    path: str
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    text_sha256: str


@dataclass(frozen=True)
class VerifiedEvidence:
    candidate: EvidenceCandidate
    citation: SourceCitation


def verify_evidence(
    scope: IndexScope, snapshot: Snapshot, candidates: Iterable[EvidenceCandidate],
) -> tuple[VerifiedEvidence, ...]:
    """Verify the whole result set in retrieval order or reject it."""
    if scope.commit != snapshot.commit:
        raise SnapshotError("Context scope and snapshot must pin the same commit.")
    files: dict[str, tuple[bytes, list[int]]] = {}
    verified = []
    for candidate in candidates:
        chunk = candidate.chunk
        if (chunk.repo_id, chunk.commit) != (scope.repo_id, scope.commit):
            raise SnapshotError("Context evidence does not match the pinned repository and commit.")
        if not isfinite(candidate.relevance) or candidate.relevance < 0:
            raise ValueError("Context evidence relevance must be nonnegative and finite.")
        if chunk.path not in files:
            data = snapshot.read_text(chunk.path).encode("utf-8")
            files[chunk.path] = data, source_line_offsets(data)
        data, starts = files[chunk.path]
        verified.append(VerifiedEvidence(candidate, _verify_citation(chunk, data, starts)))
    return tuple(verified)


def _verify_citation(chunk: CodeChunk, data: bytes, starts: list[int]) -> SourceCitation:
    start, end = chunk.start_byte, chunk.end_byte
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data):
        raise SnapshotError("Context evidence has an invalid source byte range.")
    exact = data[start:end]
    if (
        type(chunk.start_line) is not int or type(chunk.end_line) is not int
        or (chunk.start_line, chunk.end_line) != (bisect_right(starts, start), bisect_right(starts, end - 1))
        or exact != chunk.text.encode("utf-8") or hashlib.sha256(exact).hexdigest() != chunk.text_sha256
    ):
        raise SnapshotError("Context evidence does not match its cited source bytes and lines.")
    if chunk.chunk_id != chunk_identity(chunk.repo_id, chunk.commit, chunk.path, start, end, chunk.text_sha256):
        raise SnapshotError("Context evidence chunk ID does not match its pinned source range.")
    return SourceCitation(
        chunk.chunk_id, chunk.repo_id, chunk.commit, chunk.path, start, end,
        chunk.start_line, chunk.end_line, chunk.text_sha256,
    )
