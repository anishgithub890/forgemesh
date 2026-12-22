"""Stage and atomically promote incremental dense indexes for pinned repositories."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from threading import Lock
from typing import Protocol

from .code_chunking import chunk_identity, chunk_python_snapshot
from .inference.embeddings import Embedding
from .repository import RepositoryInventory, Snapshot, SnapshotError
from .vector_index import DenseMatch, EmbeddingSpace, IndexedChunk, IndexScope, IndexScopeError, InMemoryVectorIndex


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> Sequence[Embedding]:
        ...


@dataclass(frozen=True)
class IndexUpdate:
    scope: IndexScope
    rebuilt_paths: tuple[str, ...]
    reused_paths: tuple[str, ...]
    removed_paths: tuple[str, ...]
    chunk_count: int


@dataclass(frozen=True)
class _IndexedFile:
    sha256: str
    entries: tuple[IndexedChunk, ...]


@dataclass(frozen=True)
class _Generation:
    scope: IndexScope
    space: EmbeddingSpace
    files: dict[str, _IndexedFile]
    index: InMemoryVectorIndex


class IncrementalVectorIndex:
    """Keep one active dense generation per repository and reuse unchanged embeddings."""

    def __init__(self) -> None:
        self._active: dict[str, _Generation] = {}
        self._lock = Lock()

    def active_scope(self, repo_id: str) -> IndexScope | None:
        with self._lock:
            generation = self._active.get(repo_id)
        return None if generation is None else generation.scope

    def rebuild(
        self,
        scope: IndexScope,
        snapshot: Snapshot,
        inventory: RepositoryInventory,
        space: EmbeddingSpace,
        embedder: EmbeddingProvider,
    ) -> IndexUpdate:
        if scope.commit != snapshot.commit or scope.commit != inventory.commit:
            raise SnapshotError("Index scope, inventory, and snapshot must pin the same commit.")
        with self._lock:
            previous = self._active.get(scope.repo_id)
            if previous is not None and scope.generation <= previous.scope.generation:
                raise IndexScopeError("Index generation must advance beyond the active generation.")

        current = {file.path: file for file in inventory.files if file.language == "python"}
        manifest = {file.path: file for file in snapshot.files}
        old_files = {} if previous is None else previous.files
        staged: dict[str, _IndexedFile] = {}
        changed = []
        for path, file in sorted(current.items()):
            reference = manifest.get(path)
            if reference is None or (file.size_bytes, file.sha256) != (reference.size_bytes, reference.sha256):
                raise SnapshotError(f"Inventory entry {path!r} does not match the snapshot manifest.")
            cached = old_files.get(path)
            if previous is not None and previous.space == space and cached is not None and cached.sha256 == file.sha256:
                snapshot.read_text(path)
                staged[path] = _IndexedFile(file.sha256, tuple(_rebind(entry, scope) for entry in cached.entries))
            else:
                changed.append(file)

        reused_paths = tuple(staged)
        for file in chunk_python_snapshot(scope.repo_id, snapshot, replace(inventory, files=tuple(changed))):
            chunks = file.symbol_chunks or file.line_chunks
            vectors = tuple(embedder.embed(tuple(chunk.text for chunk in chunks))) if chunks else ()
            if len(chunks) != len(vectors):
                raise ValueError("Embedding provider returned the wrong number of vectors.")
            staged[file.path] = _IndexedFile(
                file.sha256, tuple(IndexedChunk(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)),
            )

        entries = tuple(entry for path in sorted(staged) for entry in staged[path].entries)
        index = InMemoryVectorIndex()
        index.publish(scope, space, entries)
        with self._lock:
            if self._active.get(scope.repo_id) is not previous:
                raise IndexScopeError("Active generation changed during staging.")
            self._active[scope.repo_id] = _Generation(scope, space, staged, index)
        return IndexUpdate(scope, tuple(file.path for file in changed), reused_paths,
                           tuple(sorted(old_files.keys() - current.keys())), len(entries))

    def search(self, query: Embedding, *, scope: IndexScope, limit: int = 5) -> tuple[DenseMatch, ...]:
        with self._lock:
            active = self._active.get(scope.repo_id)
        if active is None or active.scope != scope:
            raise IndexScopeError("No active index for the requested repository, commit, and generation.")
        return active.index.search(query, scope=scope, limit=limit)


def _rebind(entry: IndexedChunk, scope: IndexScope) -> IndexedChunk:
    chunk = entry.chunk
    identity = chunk_identity(scope.repo_id, scope.commit, chunk.path, chunk.start_byte, chunk.end_byte, chunk.text_sha256)
    return IndexedChunk(replace(chunk, commit=scope.commit, chunk_id=identity), entry.embedding)
