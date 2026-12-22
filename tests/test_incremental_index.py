import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day034_incremental_index import (
    ADD, DELETE, KEEP, PATHS, QUERY, SPACE, STATS, FixtureEmbedder, create_incremental_fixture, rebuild_fixture,
)
from forgemesh.incremental_index import IncrementalVectorIndex
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope, IndexScopeError


class TestIncrementalIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.repo = Path(directory) / "source"
        before, after = create_incremental_fixture(cls.repo)
        cls.previous = IndexScope("fixture", before, 1)
        cls.next = IndexScope("fixture", after, 2)

    def setUp(self):
        self.index = IncrementalVectorIndex()
        rebuild_fixture(self.index, self.repo, self.previous, FixtureEmbedder())

    def test_reuses_unchanged_vectors_and_matches_a_full_rebuild(self):
        before = {match.chunk.path: match for match in self.index.search(QUERY, scope=self.previous)}
        embedder = FixtureEmbedder()
        update = rebuild_fixture(self.index, self.repo, self.next, embedder)
        self.assertEqual(update.rebuilt_paths, (ADD, STATS))
        self.assertEqual(update.reused_paths, (KEEP,))
        self.assertEqual(update.removed_paths, (DELETE,))
        self.assertEqual(len(embedder.batches), 2)
        after = {match.chunk.path: match for match in self.index.search(QUERY, scope=self.next)}
        self.assertEqual(set(after), {ADD, KEEP, STATS})
        self.assertTrue(all(match.chunk.commit == self.next.commit for match in after.values()))
        self.assertEqual(after[KEEP].chunk.text_sha256, before[KEEP].chunk.text_sha256)
        self.assertNotEqual(after[KEEP].chunk.chunk_id, before[KEEP].chunk.chunk_id)
        self.assertEqual(after[KEEP].score, before[KEEP].score)
        with self.assertRaises(IndexScopeError):
            self.index.search(QUERY, scope=self.previous)
        full = IncrementalVectorIndex()
        rebuild_fixture(full, self.repo, self.next, FixtureEmbedder())
        self.assertEqual(full.search(QUERY, scope=self.next), self.index.search(QUERY, scope=self.next))

    def test_interruption_after_one_batch_keeps_previous_and_allows_retry(self):
        before = self.index.search(QUERY, scope=self.previous)
        embedder = FixtureEmbedder(interrupt_after=1)
        with self.assertRaises(InterruptedError):
            rebuild_fixture(self.index, self.repo, self.next, embedder)
        self.assertEqual(len(embedder.batches), 1)
        self.assertEqual(self.index.active_scope("fixture"), self.previous)
        self.assertEqual(self.index.search(QUERY, scope=self.previous), before)
        with self.assertRaises(IndexScopeError):
            self.index.search(QUERY, scope=self.next)
        rebuild_fixture(self.index, self.repo, self.next, FixtureEmbedder())
        self.assertEqual(self.index.active_scope("fixture"), self.next)

    def test_model_revision_change_invalidates_cached_embeddings(self):
        updated = replace(SPACE, model_revision="v2")
        embedder = FixtureEmbedder(updated)
        report = rebuild_fixture(self.index, self.repo, self.next, embedder, space=updated)
        self.assertEqual(report.rebuilt_paths, (ADD, KEEP, STATS))
        self.assertEqual(report.reused_paths, ())
        self.assertEqual(len(embedder.batches), 3)
        with self.assertRaisesRegex(ValueError, "revision"):
            self.index.search(QUERY, scope=self.next)
        self.assertEqual(len(self.index.search(replace(QUERY, model_revision="v2"), scope=self.next)), 3)

    def test_wrong_vector_count_and_tampered_unchanged_source_cannot_publish(self):
        with self.assertRaisesRegex(ValueError, "number of vectors"):
            rebuild_fixture(self.index, self.repo, self.next, Mock(embed=Mock(return_value=())))
        inventory = inventory_repository(self.repo, self.next.commit, allowed_paths=PATHS)
        with export_snapshot(self.repo, self.next.commit, allowed_paths={file.path for file in inventory.files}) as snap:
            file = snap.root / KEEP
            file.chmod(0o600)
            file.write_bytes(file.read_bytes().replace(b"identity", b"modified"))
            with self.assertRaisesRegex(SnapshotError, "manifest"):
                self.index.rebuild(self.next, snap, inventory, SPACE, FixtureEmbedder())
        self.assertEqual(self.index.active_scope("fixture"), self.previous)

    def test_concurrent_publication_prevents_staged_generation_overwrite(self):
        newest = replace(self.next, generation=3)
        embedder = FixtureEmbedder()

        def embed(texts):
            if not embedder.batches:
                self.assertEqual(self.index.active_scope("fixture"), self.previous)
                rebuild_fixture(self.index, self.repo, newest, FixtureEmbedder())
            return embedder.embed(texts)

        with self.assertRaisesRegex(IndexScopeError, "changed during staging"):
            rebuild_fixture(self.index, self.repo, self.next, Mock(embed=embed))
        self.assertEqual(self.index.active_scope("fixture"), newest)
        self.assertEqual(len(self.index.search(QUERY, scope=newest)), 3)

    def test_snapshot_without_eligible_code_can_replace_the_index(self):
        inventory = inventory_repository(self.repo, self.next.commit, allowed_paths={"README.md"})
        with export_snapshot(self.repo, self.next.commit, allowed_paths={"README.md"}) as snapshot:
            embedder = FixtureEmbedder()
            report = self.index.rebuild(self.next, snapshot, inventory, SPACE, embedder)
        self.assertEqual(report.removed_paths, tuple(sorted((DELETE, KEEP, STATS))))
        self.assertEqual(report.chunk_count, 0)
        self.assertEqual(embedder.batches, [])
        self.assertEqual(self.index.search(QUERY, scope=self.next), ())
