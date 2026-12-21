import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day019_independent_tests import REPOSITORY_TEST, create_statistics_fixture
from forgemesh.application.patches import propose_patch
from forgemesh.application.verification import verify_fixture_candidate
from forgemesh.executor import CheckResult, ExecutionResult, SandboxExecutor, SandboxUnavailable
from forgemesh.repository import export_snapshot
from forgemesh.verification_fixture import (
    ACCEPTANCE_ID, BASELINE_PROFILE, CANDIDATE_PROFILE, REGRESSION_ID, REPAIRED_SOURCE, SOURCE_PATH,
)


BASELINE = ExecutionResult("failed", 1, 0.1, "baseline report", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
))
PASSED = ExecutionResult("passed", 0, 0.2, "candidate report", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed"),
))


class TestIndependentVerification(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        commit = create_statistics_fixture(self.repo)
        self.snapshot = self.enterContext(export_snapshot(
            self.repo, commit, allowed_paths={SOURCE_PATH, REPOSITORY_TEST}
        ))
        self.candidate = propose_patch(self.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})
        self.executor = Mock(spec=SandboxExecutor)

    def test_verifies_only_matching_complete_baseline_and_candidate_results(self):
        self.executor.run.side_effect = [BASELINE, PASSED]
        report = verify_fixture_candidate(self.snapshot, self.candidate, self.executor)

        self.assertEqual(report.verdict, "verified")
        self.assertEqual(report.base_commit, self.snapshot.commit)
        self.assertEqual(report.candidate_sha256, self.candidate.diff_sha256)
        self.assertEqual(len(report.profile_revision), 64)
        self.assertEqual(report.baseline.failure_ids, (ACCEPTANCE_ID,))
        self.assertEqual(report.candidate.failure_ids, ())
        self.assertEqual(report.candidate.output_sha256, hashlib.sha256(PASSED.output.encode()).hexdigest())
        self.assertEqual([call.args[0] for call in self.executor.run.call_args_list], [BASELINE_PROFILE, CANDIDATE_PROFILE])

    def test_deleting_repository_test_is_rejected_before_running_profiles(self):
        deleted = propose_patch(self.snapshot, REPOSITORY_TEST, "from stats import mean\n", allowed_paths={REPOSITORY_TEST})
        report = verify_fixture_candidate(self.snapshot, deleted, self.executor)

        self.assertEqual(report.verdict, "failed")
        self.assertIsNone(report.candidate)
        self.executor.run.assert_not_called()

    def test_timeout_or_missing_candidate_check_is_inconclusive(self):
        for candidate_result in (
            ExecutionResult("timed_out", -9, 0.01, "", False),
            ExecutionResult("passed", 0, 0.2, "", False, (CheckResult(ACCEPTANCE_ID, "passed"),)),
        ):
            with self.subTest(result=candidate_result):
                self.executor.run.side_effect = [BASELINE, candidate_result]
                report = verify_fixture_candidate(self.snapshot, self.candidate, self.executor)

                self.assertEqual(report.verdict, "inconclusive")
                self.assertEqual(report.candidate.status, candidate_result.status)

    def test_new_regression_fails_verification_even_if_acceptance_passes(self):
        regression = ExecutionResult("failed", 1, 0.2, "regression", False, (
            CheckResult(REGRESSION_ID, "failed"), CheckResult(ACCEPTANCE_ID, "passed"),
        ))
        self.executor.run.side_effect = [BASELINE, regression]
        report = verify_fixture_candidate(self.snapshot, self.candidate, self.executor)

        self.assertEqual(report.verdict, "failed")
        self.assertEqual(report.candidate.failure_ids, (REGRESSION_ID,))

    def test_missing_baseline_cannot_be_verified(self):
        self.executor.run.side_effect = SandboxUnavailable("Fixture backend absent")
        report = verify_fixture_candidate(self.snapshot, self.candidate, self.executor)

        self.assertEqual(report.verdict, "inconclusive")
        self.assertIsNone(report.baseline)
        self.executor.run.assert_called_once_with(BASELINE_PROFILE)
