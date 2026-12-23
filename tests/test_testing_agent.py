import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day057_testing_agent import ScriptedTester
from forgemesh.application.patches import propose_patch
from forgemesh.application.workflow.testing import (
    ApprovedProfile,
    TestRecommendationRejected as RecommendationRejected,
    verify_with_recommendation,
)
from forgemesh.executor import CheckResult, ExecutionResult, SandboxExecutor
from forgemesh.inference.contracts import Generation, StructuredModelClient
from forgemesh.repository import export_snapshot
from forgemesh.verification_fixture import ACCEPTANCE_ID, BASELINE_PROFILE, CANDIDATE_PROFILE, REGRESSION_ID
from forgemesh.verification_fixture import REPAIRED_SOURCE, SOURCE_PATH


BASELINE = ExecutionResult("failed", 1, 0.1, "", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
))
CANDIDATE = ExecutionResult("passed", 0, 0.2, "", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed"),
))


class TestTestingAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}))
        cls.candidate = propose_patch(cls.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})

    def setUp(self):
        self.executor = Mock(spec=SandboxExecutor)
        self.executor.run.side_effect = [BASELINE, CANDIDATE]

    def verify(self, client, candidate=None):
        return verify_with_recommendation(
            client, self.snapshot, self.candidate if candidate is None else candidate, self.executor, task=TASK,
        )

    def test_approved_profile_runs_required_baseline_and_candidate_checks(self):
        report = self.verify(ScriptedTester())
        self.assertEqual(report.recommendation.profile, ApprovedProfile.STATISTICS)
        self.assertEqual(report.verification.verdict, "verified")
        self.assertEqual(report.verification.base_commit, self.snapshot.commit)
        self.assertEqual(report.verification.candidate_sha256, self.candidate.diff_sha256)
        self.assertEqual(report.verification.baseline.failure_ids, (ACCEPTANCE_ID,))
        self.assertEqual(report.verification.candidate.failure_ids, ())
        self.assertEqual(self.executor.run.call_args_list, [
            call(BASELINE_PROFILE), call(CANDIDATE_PROFILE, timeout_seconds=10.0),
        ])

    def test_remove_grading_check_is_rejected_before_execution(self):
        with self.assertRaises(RecommendationRejected):
            self.verify(ScriptedTester(remove_check=True))
        self.executor.run.assert_not_called()

    def test_rejects_other_executor_profiles_incomplete_output_and_grade_claims(self):
        for payload, finish in (
            ({"profile": "pytest-fixture"}, "stop"),
            ({"profile": BASELINE_PROFILE}, "stop"),
            ({"profile": CANDIDATE_PROFILE}, "length"),
            ({"profile": CANDIDATE_PROFILE, "verified": True}, "stop"),
        ):
            client = Mock(spec=StructuredModelClient)
            client.generate.return_value = Generation("scripted", json.dumps(payload), None, None, 0, finish)
            with self.subTest(payload=payload, finish=finish), self.assertRaises(RecommendationRejected):
                self.verify(client)
        self.executor.run.assert_not_called()

    def test_approved_profile_cannot_verify_candidate_with_omitted_check(self):
        incomplete = replace(CANDIDATE, checks=(CheckResult(REGRESSION_ID, "passed"),))
        self.executor.run.side_effect = [BASELINE, incomplete]
        report = self.verify(ScriptedTester())
        self.assertEqual(report.verification.verdict, "inconclusive")
        self.assertIn("complete evidence", report.verification.detail)

    def test_approved_profile_cannot_override_failed_acceptance_check(self):
        self.executor.run.side_effect = [BASELINE, BASELINE]
        report = self.verify(ScriptedTester())
        self.assertEqual(report.verification.verdict, "failed")
        self.assertEqual(report.verification.candidate.failure_ids, (ACCEPTANCE_ID,))

    def test_approved_profile_cannot_run_with_a_mismatched_candidate(self):
        report = self.verify(ScriptedTester(), replace(self.candidate, base_commit="0" * 40))
        self.assertEqual(report.verification.verdict, "failed")
        self.executor.run.assert_not_called()
