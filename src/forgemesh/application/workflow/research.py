"""Return verified, read-only source evidence for a research query."""

from typing import Protocol

from forgemesh.bm25 import LexicalMatch
from forgemesh.repository import Snapshot, SnapshotError
from forgemesh.source_evidence import EvidenceCandidate, VerifiedEvidence, verify_evidence
from forgemesh.vector_index import IndexScope


class LexicalRetriever(Protocol):
    def search(self, query: str, *, scope: IndexScope, limit: int) -> tuple[LexicalMatch, ...]:
        """Return ranked candidates for the requested repository and revision."""


def research(
    scope: IndexScope, snapshot: Snapshot, retriever: LexicalRetriever, *, query: str, limit: int = 5,
) -> tuple[VerifiedEvidence, ...]:
    """Retrieve a bounded result set and verify every citation before returning it."""
    if scope.commit != snapshot.commit:
        raise SnapshotError("Research scope and snapshot must pin the same commit.")
    if not query.strip():
        raise ValueError("Research requires a nonempty query.")
    if type(limit) is not int or limit < 1:
        raise ValueError("Research limit must be a positive integer.")
    matches = retriever.search(query, scope=scope, limit=limit)
    if len(matches) > limit:
        raise ValueError("The retriever returned more matches than requested.")
    return verify_evidence(scope, snapshot, (EvidenceCandidate(match.chunk, match.score) for match in matches))
