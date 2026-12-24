import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from zipfile import ZipFile

from examples.day014_repository_snapshot import fixture_git
from examples.day019_independent_tests import create_statistics_fixture
from examples.day042_rate_limiting import Clock
from forgemesh.application.git_review import ReviewRejected, capture_review_base
from forgemesh.application.patches import propose_patch
from forgemesh.application.verification import VerificationReport
from forgemesh.application.workflow.approval import ApprovalDenied, ApprovalStore
from forgemesh.repository import inspect_repository
from forgemesh.verification_fixture import REPAIRED_SOURCE, SOURCE_PATH


class TestApprovalStore(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.repo = self.root / "source"
        self.commit = create_statistics_fixture(self.repo)
        self.base = self.enterContext(capture_review_base(self.repo, selected_paths={SOURCE_PATH}))
        self.candidate = propose_patch(self.base.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})
        self.verification = VerificationReport(self.commit, self.candidate.diff_sha256, verdict="verified")
        self.database = self.root / "approvals.sqlite"
        self.destination = self.root / "review.zip"
        self.clock = Clock()
        self.store = ApprovalStore(self.database, clock=self.clock)

    def approve(self, verification=None):
        return self.store.approve(
            self.base, self.candidate, self.verification if verification is None else verification,
            run_id="run", actor="human", destination=self.destination, ttl_seconds=5,
        )

    def export(self, approval, *, store=None, candidate=None, actor="human", run_id="run", destination=None):
        return (self.store if store is None else store).export(
            approval.approval_id, self.base, self.candidate if candidate is None else candidate,
            run_id=run_id, actor=actor, destination=self.destination if destination is None else destination,
            allowed_paths={SOURCE_PATH},
        )

    def test_approval_survives_reopen_and_exports_exact_patch_once(self):
        approval = self.approve()
        reopened = ApprovalStore(self.database, clock=self.clock)
        self.assertEqual(reopened.load(approval.approval_id), approval)
        archive = self.export(approval, store=reopened)
        with ZipFile(archive) as bundle:
            self.assertEqual(bundle.read("candidate.patch"), self.candidate.diff.encode())
        self.assertIsNotNone(reopened.load(approval.approval_id).consumed_at)
        with self.assertRaisesRegex(ApprovalDenied, "consumed"):
            self.export(approval, store=reopened)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_changed_diff_and_forged_hash_are_denied_without_consuming(self):
        approval = self.approve()
        changed = propose_patch(
            self.base.snapshot, SOURCE_PATH, REPAIRED_SOURCE.replace("return 0.0", "return 1.0"),
            allowed_paths={SOURCE_PATH},
        )
        for candidate in (changed, replace(changed, diff_sha256=self.candidate.diff_sha256)):
            with self.subTest(candidate=candidate), self.assertRaises(ApprovalDenied):
                self.export(approval, candidate=candidate)
        self.assertFalse(self.destination.exists())
        self.assertIsNone(self.store.load(approval.approval_id).consumed_at)

    def test_actor_run_and_destination_are_part_of_scope(self):
        approval = self.approve()
        for kwargs in ({"actor": "other"}, {"run_id": "other"}, {"destination": self.root / "different.zip"}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ApprovalDenied, "approved action and scope"):
                self.export(approval, **kwargs)
        self.assertIsNone(self.store.load(approval.approval_id).consumed_at)

    def test_expiry_at_exact_boundary_and_clock_before_issuance(self):
        approval = self.approve()
        for now in (-1, 5):
            self.clock.now = now
            with self.subTest(now=now), self.assertRaisesRegex(ApprovalDenied, "expired"):
                self.export(approval)
        self.assertFalse(self.destination.exists())
        self.assertIsNone(self.store.load(approval.approval_id).consumed_at)

    def test_failed_or_mismatched_verification_cannot_be_approved(self):
        for verification in (
            replace(self.verification, verdict="failed"),
            replace(self.verification, candidate_sha256="0" * 64),
        ):
            with self.subTest(verification=verification), self.assertRaisesRegex(ApprovalDenied, "verification"):
                self.approve(verification)

    def test_competing_exports_only_consume_one_approval(self):
        approval = self.approve()
        barrier = Barrier(2)

        def attempt():
            store = ApprovalStore(self.database, clock=self.clock)
            barrier.wait(timeout=3)
            try:
                self.export(approval, store=store)
            except ApprovalDenied:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))
        self.assertCountEqual(results, [True, False])

    def test_moved_base_blocks_export_and_consumed_consent_is_not_replayed(self):
        approval = self.approve()
        fixture_git(self.repo, "commit", "--allow-empty", "-qm", "Move source")
        with self.assertRaisesRegex(ReviewRejected, "reviewed base commit"):
            self.export(approval)
        self.assertFalse(self.destination.exists())
        self.assertIsNotNone(self.store.load(approval.approval_id).consumed_at)
