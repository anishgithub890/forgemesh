import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day019_independent_tests import REPOSITORY_TEST, create_statistics_fixture
from forgemesh.application.patches import propose_patch
from forgemesh.application.workflow.independent_grading import evidence_digest, grade_independently
from forgemesh.executor import CheckResult, ExecutionResult, SandboxExecutor, grader_manifest_digest, _staged_grader_digest
from forgemesh.repository import export_snapshot
from forgemesh.verification_fixture import ACCEPTANCE_ID, GRADER_TESTS, REGRESSION_ID, REPAIRED_SOURCE, SOURCE_PATH


class TestIndependentGrading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(TemporaryDirectory()))
        repo = root / "source"
        commit = create_statistics_fixture(repo)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths={SOURCE_PATH, REPOSITORY_TEST}))
        cls.candidate = propose_patch(cls.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})

    def setUp(self):
        digest = grader_manifest_digest()
        self.baseline = ExecutionResult("failed", 1, 0.1, "baseline", False, (
            CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
        ), digest, True)
        self.passed = ExecutionResult("passed", 0, 0.1, "candidate", False, (
            CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed"),
        ), digest, True)
        self.executor = Mock(spec=SandboxExecutor)

    def test_verified_grade_fingerprints_baseline_candidate_and_report(self):
        self.executor.run.side_effect = [self.baseline, self.passed]
        grade = grade_independently(self.snapshot, self.candidate, self.executor)
        self.assertTrue(grade.policy_passed)
        self.assertEqual(grade.verification.verdict, "verified")
        self.assertEqual(grade.baseline_sha256, evidence_digest(grade.verification.baseline))
        self.assertEqual(grade.report_sha256, evidence_digest(grade.verification))
        self.assertNotEqual(grade.candidate_report_sha256, grade.baseline_sha256)

    def test_missing_or_changed_grader_manifest_fails_gate(self):
        for candidate in (replace(self.passed, grader_manifest_sha256="0" * 64),
                          replace(self.passed, grader_integrity=None, grader_manifest_sha256=None)):
            self.executor.run.side_effect = [self.baseline, candidate]
            grade = grade_independently(self.snapshot, self.candidate, self.executor)
            self.assertFalse(grade.policy_passed)
            self.assertEqual(grade.verification.verdict, "failed")

    def test_repository_test_edit_is_denied_before_grader_dispatch(self):
        candidate = propose_patch(self.snapshot, REPOSITORY_TEST, "from stats import mean\n",
                                  allowed_paths={REPOSITORY_TEST})
        grade = grade_independently(self.snapshot, candidate, self.executor)
        self.assertFalse(grade.policy_passed)
        self.assertEqual(grade.verification.verdict, "failed")
        self.executor.run.assert_not_called()

    def test_staged_manifest_detects_modified_or_added_test_file(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        test = root / "test_independent_stats.py"
        test.write_text(GRADER_TESTS, encoding="utf-8")
        self.assertEqual(_staged_grader_digest(root), grader_manifest_digest())
        test.write_text("def test_modified(): pass\n", encoding="utf-8")
        self.assertNotEqual(_staged_grader_digest(root), grader_manifest_digest())
        (root / "test_extra.py").touch()
        self.assertIsNone(_staged_grader_digest(root))
