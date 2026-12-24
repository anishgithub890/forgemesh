import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day066_failure_recovery import checkpoint_case, profile_case, runtime_case
from forgemesh.application.workflow.checkpointing import CheckpointCorrupt, CheckpointStore


class TestFailureRecovery(unittest.TestCase):
    def test_runtime_recovery_is_bounded(self):
        baseline = runtime_case(retries=1)
        recovered = runtime_case(retries=3)
        persistent = runtime_case(retries=3, persistent=True)
        self.assertEqual((baseline["status"], baseline["dispatches"]), ("unresolved", 1))
        self.assertEqual((recovered["status"], recovered["dispatches"]), ("recovered", 2))
        self.assertEqual((persistent["status"], persistent["dispatches"]), ("unresolved", 3))

    def test_deadline_disallows_recovery_retry(self):
        report = runtime_case(retries=3, timeout=True)
        self.assertEqual((report["status"], report["dispatches"]), ("unresolved", 1))
        self.assertEqual(report["error"], "RequestDeadlineExceeded")

    def test_persistent_failed_profile_cannot_verify(self):
        report = profile_case()
        self.assertEqual((report["status"], report["verdict"]), ("unresolved", "failed"))
        self.assertEqual(report["profile_calls"], 2)
        self.assertTrue(report["source_unchanged"])

    def test_corrupted_and_reconcilable_checkpoints(self):
        corrupted = checkpoint_case(corrupted=True)
        recovered = checkpoint_case(corrupted=False)
        self.assertEqual((corrupted["status"], corrupted["external_receipts"]), ("unresolved", 1))
        self.assertEqual(corrupted["error"], "CheckpointCorrupt")
        self.assertEqual((recovered["status"], recovered["external_receipts"]), ("finished", 2))
        self.assertIn("reconciled", recovered["events"])


class TestCheckpointIntegrity(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "checkpoint.sqlite"
        self.store = CheckpointStore(self.path)
        initial = self.store.create("run", "repository", "a" * 40)
        pending = self.store.begin_action(initial, "research")
        self.state = self.store.complete_action(pending, "b" * 64)

    def corrupt(self, sql):
        with sqlite3.connect(self.path) as db:
            db.execute(sql)

    def test_corrupted_progress_prevents_read_and_mutation(self):
        self.corrupt("UPDATE checkpoint_runs SET completed_actions = 0")
        reopened = CheckpointStore(self.path)
        with self.assertRaises(CheckpointCorrupt):
            reopened.load(self.state.run_id)
        with self.assertRaises(CheckpointCorrupt):
            reopened.begin_action(self.state, "review")
        self.assertEqual(len(reopened.events(self.state.run_id)), 3)

    def test_unmatched_completion_event_is_rejected(self):
        self.corrupt("UPDATE checkpoint_events SET action_id = 'bad' WHERE kind = 'completed'")
        with self.assertRaisesRegex(CheckpointCorrupt, "without matching intent"):
            self.store.load(self.state.run_id)

    def test_missing_history_is_rejected(self):
        self.corrupt("DELETE FROM checkpoint_events WHERE kind = 'intent'")
        with self.assertRaises(CheckpointCorrupt):
            self.store.load(self.state.run_id)

    def test_pinned_scope_must_match_on_recovery(self):
        self.corrupt("UPDATE checkpoint_runs SET repo_id = 'other'")
        with self.assertRaisesRegex(CheckpointCorrupt, "scope"):
            self.store.load(self.state.run_id, repo_id=self.state.repo_id, base_commit=self.state.base_commit)
