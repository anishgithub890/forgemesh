import unittest
from unittest.mock import patch

from examples.day011_agent_architecture import ScriptedClient
from examples.day051_state_machines import run_graph
from forgemesh.application.agent import LoopBudget
from forgemesh.application.workflow.state_machine import (
    IllegalTransitionError,
    Stage,
    UnknownNodeError,
    allowed_transitions,
    transition,
)


class TestStateMachine(unittest.TestCase):
    def test_acting_has_three_explicit_outcomes(self):
        self.assertEqual(transition("queued", "acting"), Stage.ACTING)
        self.assertEqual(allowed_transitions(Stage.ACTING), {Stage.FINISHED, Stage.REJECTED, Stage.UNRESOLVED})
        for stage in allowed_transitions(Stage.ACTING):
            self.assertEqual(transition(Stage.ACTING, stage), stage)
            self.assertEqual(allowed_transitions(stage), frozenset())

    def test_known_but_illegal_edges_are_rejected(self):
        for source, target in (
            ("queued", "finished"), ("acting", "acting"), ("finished", "acting"),
            ("rejected", "acting"), ("unresolved", "acting"),
        ):
            with self.subTest(source=source, target=target), self.assertRaises(IllegalTransitionError):
                transition(source, target)

    def test_unknown_source_and_destination_are_rejected(self):
        for source, target in (("missing", "acting"), ("queued", "missing")):
            with self.subTest(source=source, target=target), self.assertRaises(UnknownNodeError):
                transition(source, target)


class TestReadOnlyGraph(unittest.TestCase):
    def run_fixture(self, client, *, budget=None):
        return run_graph(
            client, "Locate normalize_email.",
            {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"},
            budget=budget,
        )

    def test_graph_completes_fixture_offline(self):
        with (
            patch.dict("os.environ", {"LANGSMITH_TRACING": "true"}),
            patch("socket.socket.connect", side_effect=AssertionError("The fixture must stay offline.")) as connect,
        ):
            state = self.run_fixture(ScriptedClient())
            connect.assert_not_called()
        self.assertEqual(state["history"], (Stage.QUEUED, Stage.ACTING, Stage.FINISHED))
        run = state["run"]
        self.assertEqual(run.status, "finished")
        self.assertEqual(run.steps, 2)
        self.assertEqual(sum(action.observation is not None for action in run.actions), 1)

    def test_unknown_model_action_reaches_rejected(self):
        state = self.run_fixture(ScriptedClient(unknown_action=True))
        self.assertEqual(state["history"], (Stage.QUEUED, Stage.ACTING, Stage.REJECTED))
        self.assertEqual(state["run"].stop_reason, "invalid_proposal")
        self.assertEqual(state["run"].actions, ())

    def test_exhausted_workflow_budget_reaches_unresolved(self):
        state = self.run_fixture(ScriptedClient(), budget=LoopBudget(max_steps=1))
        self.assertEqual(state["history"], (Stage.QUEUED, Stage.ACTING, Stage.UNRESOLVED))
        self.assertEqual(state["run"].stop_reason, "step_budget")
        self.assertEqual(state["run"].actions, ())
