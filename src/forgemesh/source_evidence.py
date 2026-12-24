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
        citation = SourceCitation(
            chunk.chunk_id, chunk.repo_id, chunk.commit, chunk.path, chunk.start_byte, chunk.end_byte,
            chunk.start_line, chunk.end_line, chunk.text_sha256,
        )
        if _read_verified(citation, data, starts) != chunk.text:
            raise SnapshotError("Context evidence does not match its cited source bytes and lines.")
        verified.append(VerifiedEvidence(candidate, citation))
    return tuple(verified)


def read_citation(scope: IndexScope, snapshot: Snapshot, citation: SourceCitation) -> str:
    """Recover exact source text from a citation without storing the text."""
    if scope.commit != snapshot.commit or (citation.repo_id, citation.commit) != (scope.repo_id, scope.commit):
        raise SnapshotError("Context evidence does not match the pinned repository and commit.")
    data = snapshot.read_text(citation.path).encode("utf-8")
    return _read_verified(citation, data, source_line_offsets(data))


def _read_verified(citation: SourceCitation, data: bytes, starts: list[int]) -> str:
    start, end = citation.start_byte, citation.end_byte
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data):
        raise SnapshotError("Context evidence has an invalid source byte range.")
    exact = data[start:end]
    if (
        type(citation.start_line) is not int or type(citation.end_line) is not int
        or (citation.start_line, citation.end_line) != (bisect_right(starts, start), bisect_right(starts, end - 1))
        or hashlib.sha256(exact).hexdigest() != citation.text_sha256
    ):
        raise SnapshotError("Context evidence does not match its cited source bytes and lines.")
    identity = chunk_identity(citation.repo_id, citation.commit, citation.path, start, end, citation.text_sha256)
    if citation.chunk_id != identity:
        raise SnapshotError("Context evidence chunk ID does not match its pinned source range.")
    try:
        return exact.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SnapshotError("Context evidence does not identify complete UTF-8 text.") from error
