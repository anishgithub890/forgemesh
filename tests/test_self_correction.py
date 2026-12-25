import unittest
from dataclasses import replace
from unittest.mock import Mock, call

from examples.day058_debug_agent import scripted_failure
from examples.day067_self_correction import regression_failure
from forgemesh.application.patches import PatchCandidate
from forgemesh.application.workflow.debug import FailureCategory, RepairFeedback, classify_failure, debug_candidate
from forgemesh.executor import CheckResult
from forgemesh.verification_fixture import ACCEPTANCE_ID, REGRESSION_ID, SOURCE_PATH


class TestSelfCorrection(unittest.TestCase):
    def setUp(self):
        self.initial = PatchCandidate("a" * 40, SOURCE_PATH, "b" * 64, "c" * 64, 1, 2, 0, "initial")
        self.revised = replace(self.initial, diff_sha256="d" * 64, diff="revised")

    def test_categorizes_only_known_complete_grader_failures(self):
        acceptance = scripted_failure(self.initial)
        regression = regression_failure(self.initial)
        both = replace(acceptance, candidate=replace(
            acceptance.candidate,
            checks=(CheckResult(REGRESSION_ID, "failed"), CheckResult(ACCEPTANCE_ID, "failed")),
            failure_ids=(REGRESSION_ID, ACCEPTANCE_ID),
        ))
        for report, category, failed in (
            (acceptance, FailureCategory.ACCEPTANCE, (ACCEPTANCE_ID,)),
            (regression, FailureCategory.REGRESSION, (REGRESSION_ID,)),
            (both, FailureCategory.MULTIPLE_CHECKS, tuple(sorted((REGRESSION_ID, ACCEPTANCE_ID)))),
        ):
            with self.subTest(category=category):
                result = classify_failure(report)
                self.assertEqual((result.category, result.failed_checks), (category, failed))

    def test_unusable_evidence_is_classified_without_retry(self):
        failure = scripted_failure(self.initial)
        for report, category in (
            (replace(failure, candidate=None), FailureCategory.CANDIDATE_REJECTED),
            (replace(failure, verdict="inconclusive", candidate=replace(
                failure.candidate, status="timed_out", checks=None,
            )), FailureCategory.VERIFICATION_TIMEOUT),
            (replace(failure, verdict="inconclusive", candidate=replace(
                failure.candidate, status="cancelled", checks=None,
            )), FailureCategory.VERIFICATION_CANCELLED),
            (replace(failure, candidate=replace(failure.candidate, failure_ids=())), FailureCategory.INCOMPLETE_EVIDENCE),
        ):
            repair = Mock()
            with self.subTest(category=category):
                result = debug_candidate(self.initial, verify=Mock(return_value=report), repair=repair)
                self.assertEqual(result.stop_reason, "no_actionable_failure")
                self.assertEqual(result.failure_category, category)
                repair.assert_not_called()

    def test_feedback_only_contains_category_approved_checks_and_remaining_budget(self):
        failure = replace(scripted_failure(self.initial), detail="Untrusted private grader log.")
        repair = Mock(return_value=self.initial)
        debug_candidate(self.initial, verify=Mock(return_value=failure), repair=repair)
        feedback = repair.call_args.args[1].model_payload()
        self.assertEqual(feedback, {
            "category": "acceptance_failure", "failed_checks": (ACCEPTANCE_ID,), "remaining_repairs": 2,
        })
        with self.assertRaises(ValueError):
            RepairFeedback(("untrusted check",), 1).model_payload()

    def test_nonconsecutive_patch_hash_stops_before_repeat_verification(self):
        verify = Mock(side_effect=[scripted_failure(self.initial), regression_failure(self.revised)])
        repair = Mock(side_effect=[self.revised, self.initial])
        result = debug_candidate(self.initial, verify=verify, repair=repair)
        self.assertEqual((result.status, result.stop_reason), ("unresolved", "repeated_patch"))
        self.assertEqual(result.repairs_attempted, 2)
        self.assertEqual(verify.call_args_list, [call(self.initial), call(self.revised)])
        self.assertEqual(result.candidate, self.revised)
