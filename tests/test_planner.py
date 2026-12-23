import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from examples.day053_planner import REPOSITORY_SUMMARY, TASK, ScriptedPlanner
from forgemesh.application.workflow.planner import PlanScopeError, TaskPlan, plan_task
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.verification_fixture import SOURCE_PATH


class TestPlanner(unittest.TestCase):
    def propose(self, client, *, allowed_paths=(SOURCE_PATH,)):
        return plan_task(client, TASK, repository_summary=REPOSITORY_SUMMARY, allowed_paths=allowed_paths)

    def test_builds_typed_steps_with_scope_and_acceptance_checks(self):
        client = Mock(spec=StructuredModelClient, wraps=ScriptedPlanner())
        plan = self.propose(client)
        self.assertIsInstance(plan, TaskPlan)
        self.assertEqual(plan.scope, (SOURCE_PATH,))
        self.assertEqual([step.action for step in plan.steps], ["inspect", "propose_change", "verify"])
        self.assertTrue(all(step.acceptance_checks and step.paths == (SOURCE_PATH,) for step in plan.steps))
        client.generate.assert_called_once()
        prompt = client.generate.call_args.args[0]
        self.assertEqual(json.loads(prompt.splitlines()[-1]), {
            "task": TASK, "repository_summary": REPOSITORY_SUMMARY, "allowed_paths": [SOURCE_PATH],
        })
        self.assertEqual(client.generate.call_args.kwargs["schema"], TaskPlan.model_json_schema())

    def test_rejects_protected_out_of_scope_and_noncanonical_proposals(self):
        for path in (".env", ".github/workflows/ci.yml", "src/other.py", "src/./stats.py", "src/../src/stats.py"):
            with self.subTest(path=path), self.assertRaises(PlanScopeError):
                self.propose(ScriptedPlanner(proposed_path=path))

    def test_scope_is_checked_before_contacting_model(self):
        for scope in ((), SOURCE_PATH, (".env",), ("src/../stats.py",)):
            client = Mock(spec=StructuredModelClient)
            with self.subTest(scope=scope), self.assertRaises(PlanScopeError):
                self.propose(client, allowed_paths=scope)
            client.generate.assert_not_called()

    def test_rejects_an_incomplete_generation_even_if_json_is_valid(self):
        completed = ScriptedPlanner().generate("", schema={})
        client = Mock(spec=StructuredModelClient)
        client.generate.return_value = replace(completed, finish_reason="length")
        with self.assertRaisesRegex(InvalidInferenceResponseError, "did not complete"):
            self.propose(client)

    def test_rejects_missing_or_blank_checks_and_execution_fields(self):
        completed = ScriptedPlanner().generate("", schema={})
        for changes in (
            {"acceptance_checks": []}, {"acceptance_checks": ["   "]},
            {"command": "fixture-only"}, {"action": "execute"}, {"paths": []},
        ):
            plan_data = json.loads(completed.content)
            plan_data["steps"][0].update(changes)
            client = Mock(spec=StructuredModelClient)
            client.generate.return_value = replace(completed, content=json.dumps(plan_data))
            with self.subTest(changes=changes), self.assertRaises(InvalidInferenceResponseError):
                self.propose(client)
