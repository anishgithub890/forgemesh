import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day025_dependency_graph import FILES, WORKER, create_graph_fixture
from examples.day042_rate_limiting import Clock
from examples.day055_research_agent import QUERY
from forgemesh.application.workflow.memory import ObservationStore
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope


class TestObservationStore(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.repo = root / "source"
        commit = create_graph_fixture(self.repo)
        self.scope = IndexScope("repo", commit, 1)
        inventory = inventory_repository(self.repo, commit, allowed_paths=FILES)
        self.snapshot = self.enterContext(export_snapshot(self.repo, commit, allowed_paths=FILES))
        files = chunk_python_snapshot(self.scope.repo_id, self.snapshot, inventory)
        index = BM25Index(self.scope, (chunk for file in files for chunk in file.symbol_chunks))
        self.evidence, = research(self.scope, self.snapshot, index, query=QUERY)
        self.clock = Clock()
        self.database = root / "observations.sqlite"
        self.store = ObservationStore(self.database, ttl_seconds=5, clock=self.clock)

    def remember(self):
        return self.store.remember(self.scope, self.snapshot, self.evidence, origin_run_id="run-1")

    def test_reopen_rehydrates_verified_source_and_provenance(self):
        saved = self.remember()
        reopened = ObservationStore(self.database, ttl_seconds=5, clock=self.clock)
        recalled, = reopened.recall(self.scope, self.snapshot)
        self.assertEqual(recalled, saved)
        self.assertEqual(recalled.citation, self.evidence.citation)
        self.assertEqual(recalled.text, self.evidence.candidate.chunk.text)
        self.assertEqual((recalled.origin_run_id, recalled.origin, recalled.trust),
                         ("run-1", "tool", "verified_source"))
        self.assertNotIn(recalled.text.encode(), self.database.read_bytes())

    def test_exact_repo_and_revision_required_even_with_existing_source(self):
        self.remember()
        other = replace(self.scope, repo_id="other")
        self.assertEqual(self.store.recall(other, self.snapshot), ())
        (self.repo / WORKER).write_text("def run():\n    return 0\n", encoding="utf-8")
        fixture_git(self.repo, "add", "--", WORKER)
        fixture_git(self.repo, "commit", "-qm", "Change worker")
        changed = replace(self.scope, commit=fixture_git(self.repo, "rev-parse", "HEAD"))
        with export_snapshot(self.repo, changed.commit, allowed_paths=FILES) as snapshot:
            self.assertEqual(self.store.recall(changed, snapshot), ())
            with self.assertRaises(SnapshotError):
                self.store.recall(self.scope, snapshot)

    def test_expiry_at_exact_boundary_removes_observation(self):
        self.remember()
        self.clock.now = 4.999
        self.assertEqual(len(self.store.recall(self.scope, self.snapshot)), 1)
        self.clock.now = 5
        self.assertEqual(self.store.recall(self.scope, self.snapshot), ())
        self.clock.now = 4
        self.assertEqual(self.store.recall(self.scope, self.snapshot), ())

    def test_forged_provenance_cannot_be_stored_or_recalled(self):
        forged = replace(self.evidence, citation=replace(self.evidence.citation, start_line=99))
        with self.assertRaises(SnapshotError):
            self.store.remember(self.scope, self.snapshot, forged, origin_run_id="forged")
        self.remember()
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE source_observations SET text_sha256 = ?", ("0" * 64,))
        with self.assertRaises(SnapshotError):
            self.store.recall(self.scope, self.snapshot)

    def test_scoped_forget_and_duplicate_observation(self):
        saved = self.remember()
        self.remember()
        self.assertEqual(len(self.store.recall(self.scope, self.snapshot)), 1)
        self.assertEqual(self.store.forget(replace(self.scope, repo_id="other"), saved.citation.chunk_id), 0)
        self.assertEqual(self.store.forget(self.scope, saved.citation.chunk_id), 1)
        self.assertEqual(self.store.recall(self.scope, self.snapshot), ())
