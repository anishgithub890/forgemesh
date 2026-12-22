"""Reindex a pinned Git revision and demonstrate interrupted promotion."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.incremental_index import IncrementalVectorIndex
from forgemesh.inference.embeddings import Embedding
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.vector_index import EmbeddingSpace, IndexScope, IndexScopeError


STATS = "src/stats.py"
KEEP = "src/stable.py"
DELETE = "src/obsolete.py"
ADD = "src/new.py"
PATHS = frozenset({STATS, KEEP, DELETE, ADD})
SPACE = EmbeddingSpace("fixture", "v1", 2)
QUERY = Embedding(SPACE.model, SPACE.model_revision, (1, 1))


class FixtureEmbedder:
    def __init__(self, space=SPACE, *, interrupt_after=None):
        self.space = space
        self.interrupt_after = interrupt_after
        self.batches = []

    def embed(self, texts):
        if len(self.batches) == self.interrupt_after:
            raise InterruptedError("Interrupted while staging embeddings.")
        self.batches.append(tuple(texts))
        return tuple(Embedding(self.space.model, self.space.model_revision, (len(text), text.count("+") + 1))
                     for text in texts)


def create_incremental_fixture(repo: Path) -> tuple[str, str]:
    create_fixture(repo)
    (repo / KEEP).write_text("def identity(value):\n    return value\n", encoding="utf-8")
    (repo / DELETE).write_text("def obsolete(value):\n    return value - 1\n", encoding="utf-8")
    fixture_git(repo, "add", "--", KEEP, DELETE)
    fixture_git(repo, "commit", "-qm", "Create first index revision")
    previous = fixture_git(repo, "rev-parse", "HEAD")
    (repo / STATS).write_text("def total(values):\n    return sum(values) + 1\n", encoding="utf-8")
    (repo / ADD).write_text("def increment(value):\n    return value + 1\n", encoding="utf-8")
    fixture_git(repo, "add", "--", STATS, ADD)
    fixture_git(repo, "rm", "--quiet", "--", DELETE)
    fixture_git(repo, "commit", "-qm", "Change indexable source files")
    return previous, fixture_git(repo, "rev-parse", "HEAD")


def rebuild_fixture(index, repo, scope, embedder, *, space=SPACE):
    inventory = inventory_repository(repo, scope.commit, allowed_paths=PATHS)
    with export_snapshot(repo, scope.commit, allowed_paths={file.path for file in inventory.files}) as snapshot:
        return index.rebuild(scope, snapshot, inventory, space, embedder)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interrupt", action="store_true", help="Interrupt staging after one embedding batch")
    args = parser.parse_args()
    index = IncrementalVectorIndex()
    embedder = FixtureEmbedder(interrupt_after=1 if args.interrupt else None)
    with TemporaryDirectory(prefix="forgemesh-incremental-fixture-") as directory:
        repo = Path(directory) / "source"
        before, after = create_incremental_fixture(repo)
        original = IndexScope("incremental-fixture", before, 1)
        next_scope = IndexScope(original.repo_id, after, 2)
        initial = rebuild_fixture(index, repo, original, FixtureEmbedder())
        started = perf_counter()
        try:
            update = rebuild_fixture(index, repo, next_scope, embedder)
        except InterruptedError:
            if not args.interrupt:
                raise
            update = None
        elapsed = perf_counter() - started

    active = index.active_scope(original.repo_id)
    inactive = next_scope if active == original else original
    try:
        index.search(QUERY, scope=inactive)
    except IndexScopeError:
        inactive_search_denied = True
    else:
        inactive_search_denied = False
    matches = index.search(QUERY, scope=active)
    print(json.dumps({
        "status": "interrupted" if update is None else "promoted",
        "initial": asdict(initial), "update": None if update is None else asdict(update),
        "active_scope": asdict(active), "inactive_search_denied": inactive_search_denied,
        "embedding_batches": len(embedder.batches), "update_seconds": elapsed,
        "matches": [
            {"path": match.chunk.path, "commit": match.chunk.commit, "chunk_id": match.chunk.chunk_id,
             "text_sha256": match.chunk.text_sha256}
            for match in matches
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
