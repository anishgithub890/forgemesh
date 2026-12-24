import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from examples.day061_checkpointing import perform_action, recover_receipt, resume_fixture
from forgemesh.application.workflow.checkpointing import CheckpointConflict, CheckpointStore
from forgemesh.application.workflow.state_machine import Stage


class TestCheckpointing(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.database = root / "checkpoints.sqlite"
        self.receipts = root / "receipts"
        self.receipts.mkdir()
        self.store = CheckpointStore(self.database)
        self.initial = self.store.create("test-run", "repository", "a" * 40)

    def test_resume_after_completed_action_without_dispatching_it_again(self):
        intent = self.store.begin_action(self.initial, "research")
        first = self.store.complete_action(intent, perform_action(intent, self.receipts))
        reopened = CheckpointStore(self.database)
        self.assertEqual(reopened.load(first.run_id), first)
        finished = resume_fixture(reopened, first, self.receipts)
        self.assertEqual((finished.stage, finished.completed_actions, finished.version), (Stage.FINISHED, 2, 5))
        self.assertEqual(len(list(self.receipts.iterdir())), 2)
        events = reopened.events(first.run_id)
        self.assertEqual([event.sequence for event in events], list(range(6)))
        self.assertEqual([event.kind for event in events],
                         ["created", "intent", "completed", "intent", "completed", "finished"])
        self.assertEqual(events[1].action_id, events[2].action_id)
        self.assertIsNotNone(events[2].output_sha256)
        self.assertEqual(resume_fixture(reopened, reopened.load(first.run_id), self.receipts), finished)
        self.assertEqual(len(reopened.events(first.run_id)), 6)

    def test_uncertain_intent_is_preserved_without_replay(self):
        intent = self.store.begin_action(self.initial, "research")
        reopened = CheckpointStore(self.database)
        loaded = reopened.load(intent.run_id)
        self.assertIsNone(recover_receipt(loaded, self.receipts))
        stopped = reopened.reconcile(loaded, None)
        self.assertEqual(stopped.stage, Stage.UNRESOLVED)
        self.assertEqual(stopped.action_id, intent.action_id)
        self.assertEqual(stopped.completed_actions, 0)
        self.assertEqual(list(self.receipts.iterdir()), [])
        self.assertEqual(reopened.events(intent.run_id)[-1].kind, "uncertain")
        self.assertEqual(resume_fixture(reopened, stopped, self.receipts), stopped)
        with self.assertRaises(CheckpointConflict):
            reopened.begin_action(stopped, "research")

    def test_reconciliation_records_confirmed_effect_without_repeating_it(self):
        intent = self.store.begin_action(self.initial, "research")
        digest = perform_action(intent, self.receipts)
        reopened = CheckpointStore(self.database)
        loaded = reopened.load(intent.run_id)
        recovered_digest = recover_receipt(loaded, self.receipts)
        self.assertEqual(recovered_digest, digest)
        recovered = reopened.reconcile(loaded, recovered_digest)
        self.assertEqual(recovered.completed_actions, 1)
        self.assertEqual(len(list(self.receipts.iterdir())), 1)
        event = reopened.events(intent.run_id)[-1]
        self.assertEqual((event.kind, event.action_id, event.output_sha256), ("reconciled", intent.action_id, digest))

    def test_failed_event_insert_rolls_back_state_change(self):
        with sqlite3.connect(self.database) as db:
            db.execute("""
                CREATE TRIGGER fail_intent BEFORE INSERT ON checkpoint_events
                WHEN NEW.kind = 'intent'
                BEGIN SELECT RAISE(ABORT, 'injected failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.begin_action(self.initial, "research")
        self.assertEqual(self.store.load(self.initial.run_id), self.initial)
        self.assertEqual([event.kind for event in self.store.events(self.initial.run_id)], ["created"])

    def test_only_one_concurrent_intent_can_claim_the_same_version(self):
        barrier = Barrier(2)

        def claim(action):
            store = CheckpointStore(self.database)
            barrier.wait(timeout=3)
            try:
                return store.begin_action(self.initial, action)
            except CheckpointConflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, ("research", "review")))
        (winner,) = (result for result in results if result is not None)
        self.assertEqual(self.store.load(self.initial.run_id), winner)
        self.assertEqual(len(self.store.events(self.initial.run_id)), 2)

    def test_stale_or_mismatched_checkpoint_cannot_complete_an_action(self):
        intent = self.store.begin_action(self.initial, "research")
        with self.assertRaises(CheckpointConflict):
            self.store.begin_action(self.initial, "review")
        with self.assertRaises(CheckpointConflict):
            self.store.complete_action(replace(intent, repo_id="other"), "b" * 64)
        with self.assertRaises(ValueError):
            self.store.complete_action(intent, "invalid receipt")
        self.assertEqual(self.store.load(intent.run_id), intent)
