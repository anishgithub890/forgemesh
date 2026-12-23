import json
import unittest
from unittest.mock import Mock, patch

from examples.day011_agent_architecture import ScriptedClient
from examples.day051_state_machines import run_graph
from forgemesh.application.agent import LoopBudget, Run
from forgemesh.application.workflow.state_machine import IllegalTransitionError, Stage
from forgemesh.application.workflow.supervisor import RoleDeniedError, Supervisor
from forgemesh.inference.contracts import Generation


SOURCES = {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"}
GOAL = "Locate normalize_email."


class TestSupervisor(unittest.TestCase):
    def test_research_can_only_be_assigned_at_an_allowed_stage(self):
        supervisor = Supervisor()
        assignment = supervisor.assign(Stage.QUEUED, "research")
        self.assertEqual((assignment.stage, assignment.role), (Stage.ACTING, "research"))
        for current in (Stage.ACTING, Stage.FINISHED, Stage.REJECTED, Stage.UNRESOLVED):
            with self.subTest(current=current), self.assertRaises(IllegalTransitionError):
                supervisor.assign(current, "research")

    def test_cannot_route_running_result_or_skip_acting(self):
        supervisor = Supervisor()
        with self.assertRaises(IllegalTransitionError):
            supervisor.outcome(Stage.ACTING, Run(GOAL))
        with self.assertRaises(IllegalTransitionError):
            supervisor.outcome(Stage.QUEUED, Run(GOAL, status="finished"))

    def test_denied_roles_never_start_worker_or_model(self):
        for role in ("developer", "unknown"):
            client = Mock(spec=ScriptedClient)
            with self.subTest(role=role), patch("examples.day051_state_machines.run_read_only") as worker:
                with self.assertRaises(RoleDeniedError):
                    run_graph(client, GOAL, SOURCES, requested_role=role)
                worker.assert_not_called()
                client.propose.assert_not_called()

    def test_supervised_graph_dispatches_only_the_authorized_research_action(self):
        client = Mock(wraps=ScriptedClient())
        state = run_graph(client, GOAL, SOURCES)
        self.assertEqual(state["assignment"].role, "research")
        self.assertEqual(state["history"], (Stage.QUEUED, Stage.ACTING, Stage.FINISHED))
        self.assertEqual(client.propose.call_count, 2)
        self.assertEqual(
            [action.observation.tool for action in state["run"].actions if action.observation],
            ["search_code"],
        )

    def test_research_cannot_expand_its_tool_permissions(self):
        client = Mock(spec=ScriptedClient)
        client.propose.return_value = Generation("scripted", json.dumps({
            "action": {"type": "tool_call", "tool": "read_fixture", "args": {
                "path": "contacts.py", "start_line": 1, "line_count": 1,
            }},
        }), None, None, 0, "stop")
        state = run_graph(client, GOAL, SOURCES)
        self.assertEqual(state["history"][-1], Stage.REJECTED)
        self.assertEqual(state["run"].stop_reason, "invalid_proposal")
        self.assertEqual(state["run"].actions, ())
        client.propose.assert_called_once()

    def test_budget_stop_does_not_start_an_extra_step_or_dispatch_a_tool(self):
        client = Mock(wraps=ScriptedClient())
        state = run_graph(client, GOAL, SOURCES, budget=LoopBudget(max_steps=1))
        self.assertEqual(state["history"], (Stage.QUEUED, Stage.ACTING, Stage.UNRESOLVED))
        self.assertEqual(state["run"].stop_reason, "step_budget")
        self.assertEqual(state["run"].actions, ())
        client.propose.assert_called_once()
