import unittest
from dataclasses import replace
from unittest.mock import Mock

from forgemesh.application.workflow.evaluation import (
    EvaluationBudget, EvaluationBudgetExceeded, TrialMeter, TrialResult, choose_workflow, summarize_trials,
)
from forgemesh.inference.contracts import Generation


def trial(condition, *, solved=True, elapsed=1.0):
    return TrialResult(condition, 0, "a" * 40, solved, True, elapsed, 2, 20, 10, "b" * 64, False, None, None)


class TestAgentEvaluation(unittest.TestCase):
    def test_more_complex_slower_or_less_successful_workflow_is_not_promoted(self):
        baseline = [trial("baseline")]
        for roles in ([trial("roles", elapsed=2)], [trial("roles", solved=False, elapsed=0.5)]):
            self.assertEqual(choose_workflow(baseline, roles), "retain_baseline")

    def test_higher_success_without_measured_regression_can_promote(self):
        baseline = [trial("baseline", solved=False, elapsed=2)]
        roles = [trial("roles", elapsed=1)]
        self.assertEqual(choose_workflow(baseline, roles), "promote_roles")
        self.assertEqual(choose_workflow(baseline, [replace(roles[0], regression=True)]), "retain_baseline")

    def test_pair_identity_and_missing_usage_are_preserved(self):
        baseline = trial("baseline")
        with self.assertRaises(ValueError):
            choose_workflow([baseline], [replace(trial("roles"), base_commit="c" * 40)])
        report = summarize_trials([replace(baseline, input_tokens=None)])
        self.assertIsNone(report["input_tokens"])
        self.assertEqual(report["output_tokens"], 10)

    def test_model_call_budget_rejects_extra_dispatch(self):
        client = Mock()
        client.generate.return_value = Generation("fixture", "{}", 20, 10, 0, "stop")
        meter = TrialMeter(EvaluationBudget(max_model_calls=1), scripted=False)
        meter.generate(client, "prompt", schema={})
        with self.assertRaises(EvaluationBudgetExceeded):
            meter.generate(client, "prompt", schema={})
        client.generate.assert_called_once()
        self.assertEqual((meter.input_tokens, meter.output_tokens), (20, 10))

    def test_token_reservation_rejects_before_dispatch_and_unknown_usage_fails(self):
        client = Mock()
        meter = TrialMeter(EvaluationBudget(max_tokens=40, max_output_tokens=10), scripted=False)
        with self.assertRaises(EvaluationBudgetExceeded):
            meter.generate(client, "oversized prompt", schema={})
        client.generate.assert_not_called()

        client.generate.return_value = Generation("fixture", "{}", None, None, 0, "stop")
        meter = TrialMeter(EvaluationBudget(), scripted=False)
        with self.assertRaisesRegex(EvaluationBudgetExceeded, "usage is unavailable"):
            meter.generate(client, "prompt", schema={})
        self.assertIsNone(meter.input_tokens)
        self.assertIsNone(meter.output_tokens)
