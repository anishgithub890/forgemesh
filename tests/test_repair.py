import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day014_repository_snapshot import fixture_git
from examples.day019_independent_tests import create_statistics_fixture
from examples.day020_single_agent_repair import ScriptedRepairClient
from forgemesh.application.repair import repair_fixture
from forgemesh.executor import CheckResult, ExecutionResult, SandboxExecutor
from forgemesh.inference.contracts import Generation
from forgemesh.repository import inspect_repository
from forgemesh.verification_fixture import ACCEPTANCE_ID, BASELINE_SOURCE, CANDIDATE_PROFILE, REGRESSION_ID, SOURCE_PATH


BASELINE = ExecutionResult("failed", 1, 0.1, "baseline", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
))
CANDIDATE = ExecutionResult("passed", 0, 0.2, "candidate", False, (
    CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed"),
))


class TestSingleAgentRepair(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        self.commit = create_statistics_fixture(self.repo)
        self.executor = Mock(spec=SandboxExecutor)
        self.executor.run.side_effect = [BASELINE, CANDIDATE]

    def run_repair(self, client=None):
        return repair_fixture(self.repo, "Fix the empty mean.", client or ScriptedRepairClient(), self.executor)

    def test_search_patch_and_independent_checks_verify_the_same_candidate(self):
        report = self.run_repair()

        self.assertEqual(report.verdict, "verified")
        self.assertTrue(report.source_unchanged)
        self.assertEqual(report.base_commit, self.commit)
        self.assertEqual([event.stage for event in report.trace], ["proposal", "observation", "proposal", "verification"])
        observation = report.trace[1].evidence[0]
        self.assertEqual(observation["commit"], self.commit)
        self.assertEqual(observation["sha256"], report.candidate.base_sha256)
        self.assertEqual(report.verification.candidate_sha256, report.candidate.diff_sha256)
        self.assertEqual((self.repo / SOURCE_PATH).read_text(), BASELINE_SOURCE)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_early_finish_cannot_become_verified(self):
        report = self.run_repair(ScriptedRepairClient(finish_early=True))

        self.assertEqual(report.verdict, "unresolved")
        self.assertEqual([(event.stage, event.detail) for event in report.trace], [("proposal", "finish")])
        self.assertIsNone(report.candidate)
        self.assertIsNone(report.verification)
        self.executor.run.assert_not_called()

    def test_unknown_tool_is_rejected_before_search_or_execution(self):
        client = Mock()
        payload = {"action": {"type": "tool_call", "tool": "write_file", "args": {"query": "mean", "limit": 1}}}
        client.propose.return_value = Generation("scripted", json.dumps(payload), None, None, 0.0, "stop")

        report = self.run_repair(client)

        self.assertEqual(report.verdict, "unresolved")
        self.assertIn("action schema", report.detail)
        self.assertFalse(report.trace)
        client.propose.assert_called_once()
        self.executor.run.assert_not_called()

    def test_incomplete_candidate_evidence_leaves_repair_unresolved(self):
        self.executor.run.side_effect = [BASELINE, ExecutionResult("timed_out", -9, 0.1, "", False)]
        report = self.run_repair()

        self.assertEqual(report.verdict, "unresolved")
        self.assertEqual(report.verification.verdict, "inconclusive")
        self.assertEqual(report.verification.candidate.status, "timed_out")

    def test_moved_source_commit_prevents_verified_repair(self):
        def execute(profile, **_kwargs):
            if profile == CANDIDATE_PROFILE:
                fixture_git(self.repo, "commit", "--allow-empty", "-qm", "Move original HEAD")
                return CANDIDATE
            return BASELINE

        self.executor.run.side_effect = execute
        report = self.run_repair()

        self.assertEqual(report.verification.verdict, "verified")
        self.assertEqual(report.verdict, "unresolved")
        self.assertFalse(report.source_unchanged)
        self.assertIn("Source checkout changed", report.detail)
