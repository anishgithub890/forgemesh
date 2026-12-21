"""Dense retrieval scoped to one published repository snapshot generation."""

from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from threading import Lock
from typing import Protocol

from .code_chunking import CodeChunk
from .inference.embeddings import Embedding, cosine_similarity


class IndexScopeError(ValueError):
    """The requested repository revision or generation is unavailable."""


@dataclass(frozen=True)
class IndexScope:
    repo_id: str
    commit: str
    generation: int

    def __post_init__(self) -> None:
        if not self.repo_id.strip() or not self.commit.strip():
            raise ValueError("A repository ID and a pinned commit are required.")
        if type(self.generation) is not int or self.generation < 1:
            raise ValueError("Index generation must be a positive integer.")


@dataclass(frozen=True)
class EmbeddingSpace:
    model: str
    model_revision: str
    dimensions: int

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.model_revision.strip():
            raise ValueError("Embedding model and revision are required.")
        if type(self.dimensions) is not int or self.dimensions < 1:
            raise ValueError("Embedding dimensions must be a positive integer.")

    def validate(self, embedding: Embedding) -> None:
        if (embedding.model, embedding.model_revision) != (self.model, self.model_revision):
            raise ValueError("Embedding model revision does not match the index.")
        if embedding.dimensions != self.dimensions:
            raise ValueError("Embedding dimensions do not match the index.")


@dataclass(frozen=True)
class IndexedChunk:
    chunk: CodeChunk
    embedding: Embedding


@dataclass(frozen=True)
class DenseMatch:
    chunk: CodeChunk
    score: float


class DenseRetriever(Protocol):
    def search(self, query: Embedding, *, scope: IndexScope, limit: int = 5) -> tuple[DenseMatch, ...]:
        """Return ranked matches for the exact repository, commit, and active generation."""
        ...


@dataclass(frozen=True)
class _Generation:
    scope: IndexScope
    space: EmbeddingSpace
    entries: tuple[IndexedChunk, ...]


class InMemoryVectorIndex:
    """Publish complete generations and perform exact cosine search in memory."""

    def __init__(self) -> None:
        self._active: dict[tuple[str, str], _Generation] = {}
        self._lock = Lock()

    def publish(self, scope: IndexScope, space: EmbeddingSpace, entries: Iterable[IndexedChunk]) -> None:
        """Validate a complete generation before atomically replacing the active one."""
        key = (scope.repo_id, scope.commit)
        staged = tuple(entries)
        seen = set()
        for entry in staged:
            chunk = entry.chunk
            if (chunk.repo_id, chunk.commit) != key:
                raise IndexScopeError("Chunk repository or commit does not match the index scope.")
            space.validate(entry.embedding)
            if chunk.chunk_id in seen:
                raise ValueError("Duplicate chunk ID in the index generation.")
            seen.add(chunk.chunk_id)

        with self._lock:
            active = self._active.get(key)
            if active is not None and scope.generation <= active.scope.generation:
                raise IndexScopeError("Index generation must advance beyond the active generation.")
            self._active[key] = _Generation(scope, space, staged)

    def search(self, query: Embedding, *, scope: IndexScope, limit: int = 5) -> tuple[DenseMatch, ...]:
        if type(limit) is not int or limit < 1:
            raise ValueError("Search limit must be a positive integer.")
        with self._lock:
            active = self._active.get((scope.repo_id, scope.commit))
        if active is None or active.scope != scope:
            raise IndexScopeError("No active index for the requested repository, commit, and generation.")

        active.space.validate(query)
        scores = (
            DenseMatch(entry.chunk, cosine_similarity(query, entry.embedding))
            for entry in active.entries
        )
        return tuple(nsmallest(limit, scores, key=lambda match: (-match.score, match.chunk.chunk_id)))
