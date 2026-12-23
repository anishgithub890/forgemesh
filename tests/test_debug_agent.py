import unittest
from dataclasses import asdict, replace
from unittest.mock import Mock

from examples.day058_debug_agent import scripted_failure
from forgemesh.application.patches import PatchCandidate, PatchRejected
from forgemesh.application.workflow.debug import RepairFeedback, debug_candidate
from forgemesh.executor import CheckResult
from forgemesh.verification_fixture import ACCEPTANCE_ID, REGRESSION_ID, SOURCE_PATH


class TestDebugAgent(unittest.TestCase):
    def setUp(self):
        self.initial = PatchCandidate("a" * 40, SOURCE_PATH, "b" * 64, "c" * 64, 1, 2, 0, "initial")
        self.revised = replace(self.initial, diff_sha256="d" * 64, diff="revised")
        self.failure = scripted_failure(self.initial)
        self.second_failure = scripted_failure(self.revised)

    def test_safe_feedback_then_verifier_success(self):
        raw = replace(self.failure, detail="private fixture log and instructions")
        passed_stage = replace(
            self.second_failure.candidate, status="passed", exit_code=0, failure_ids=(),
            checks=(CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed")),
        )
        verified = replace(self.second_failure, verdict="verified", candidate=passed_stage)
        verify = Mock(side_effect=[raw, verified])
        repair = Mock(return_value=self.revised)

        report = debug_candidate(self.initial, verify=verify, repair=repair)

        self.assertEqual((report.status, report.repairs_attempted), ("verified", 1))
        self.assertEqual(report.candidate, self.revised)
        self.assertIs(report.verification, verified)
        repair.assert_called_once_with(self.initial, RepairFeedback((ACCEPTANCE_ID,), 2))
        feedback = repair.call_args.args[1]
        self.assertEqual(asdict(feedback), {"failed_checks": (ACCEPTANCE_ID,), "remaining_repairs": 2})

    def test_repeated_check_stops_after_a_distinct_patch_despite_changed_output(self):
        stage = self.second_failure.candidate
        later = replace(self.second_failure, candidate=replace(
            stage, duration_seconds=4, output_sha256="e" * 64, checks=tuple(reversed(stage.checks)),
        ))
        verify = Mock(side_effect=[self.failure, later])
        repair = Mock(return_value=self.revised)
        report = debug_candidate(self.initial, verify=verify, repair=repair)
        self.assertEqual((report.status, report.stop_reason), ("unresolved", "repeated_failure"))
        self.assertEqual(report.candidate, self.revised)
        self.assertEqual(report.repairs_attempted, 1)
        self.assertEqual(verify.call_count, 2)

    def test_budget_exhaustion_after_different_failure(self):
        changed = replace(self.second_failure, candidate=replace(
            self.second_failure.candidate,
            checks=(CheckResult(ACCEPTANCE_ID, "passed"), CheckResult(REGRESSION_ID, "failed")),
            failure_ids=(REGRESSION_ID,),
        ))
        repair = Mock(return_value=self.revised)
        report = debug_candidate(
            self.initial, verify=Mock(side_effect=[self.failure, changed]), repair=repair, max_repairs=1,
        )
        self.assertEqual((report.status, report.stop_reason), ("unresolved", "budget_exhausted"))
        repair.assert_called_once_with(self.initial, RepairFeedback((ACCEPTANCE_ID,), 1))

    def test_missing_mismatched_or_invalid_feedback_never_reaches_repair(self):
        for evidence, reason in (
            (replace(self.failure, verdict="inconclusive"), "no_actionable_failure"),
            (replace(self.failure, candidate_sha256="f" * 64, verdict="verified"), "evidence_mismatch"),
            (replace(self.failure, candidate=replace(
                self.failure.candidate, checks=(CheckResult("untrusted test name", "failed"),),
            )), "no_actionable_failure"),
        ):
            with self.subTest(reason=reason):
                repair = Mock()
                report = debug_candidate(self.initial, verify=Mock(return_value=evidence), repair=repair)
                self.assertEqual((report.status, report.stop_reason), ("unresolved", reason))
                repair.assert_not_called()

    def test_unchanged_out_of_scope_and_rejected_repairs_do_not_reach_verifier(self):
        for repair, reason in (
            (Mock(return_value=self.initial), "candidate_unchanged"),
            (Mock(return_value=replace(self.revised, path="other.py")), "candidate_out_of_scope"),
            (Mock(side_effect=PatchRejected("private validation detail")), "repair_rejected"),
        ):
            with self.subTest(reason=reason):
                verify = Mock(return_value=self.failure)
                report = debug_candidate(self.initial, verify=verify, repair=repair)
                self.assertEqual((report.status, report.stop_reason), ("unresolved", reason))
                self.assertEqual(report.candidate, self.initial)
                verify.assert_called_once_with(self.initial)
