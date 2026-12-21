import json
import unittest
from unittest.mock import Mock, patch

from forgemesh.application.agent import run_read_only
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceTimeoutError


SEARCH = {
    "type": "tool_call", "tool": "search_code", "args": {"query": "normalize_email", "limit": 1}
}
FIXTURE = {"contacts.py": "# helpers\ndef normalize_email(value):\n    return value.strip().lower()\n"}


def proposed(action: dict) -> Generation:
    return Generation("scripted", json.dumps({"action": action}), None, None, 0, "stop")


class TestReadOnlyAgent(unittest.TestCase):
    def test_search_observation_informs_the_next_proposal(self):
        client = Mock()
        client.propose.side_effect = [proposed(SEARCH), proposed({"type": "finish", "summary": "Found it."})]

        run = run_read_only(client, "Locate normalize_email.", FIXTURE)

        self.assertEqual(run.status, "finished")
        self.assertEqual(len(run.actions), 2)
        initial, after_search = [call.args[0] for call in client.propose.call_args_list]
        self.assertEqual(initial.goal, "Locate normalize_email.")
        self.assertEqual(initial.actions, ())
        self.assertEqual(after_search.actions, run.actions[:1])
        observation = after_search.actions[0].observation
        self.assertIsNotNone(observation)
        self.assertEqual(observation.call_id, "read-1")
        self.assertEqual(observation.result, "contacts.py:2: def normalize_email(value):")
        self.assertEqual(run.actions[-1].proposal.summary, "Found it.")

    def test_unknown_action_is_rejected_before_dispatch(self):
        client = Mock()
        for invalid_action in ({"type": "unknown"}, {**SEARCH, "tool": "write_file"}):
            with self.subTest(action=invalid_action), patch("forgemesh.application.workflow.loop.ToolRegistry.dispatch") as dispatch:
                client.propose.reset_mock(return_value=True)
                client.propose.return_value = proposed(invalid_action)

                run = run_read_only(client, "Search the fixture.", FIXTURE)

                self.assertEqual(run.status, "rejected")
                self.assertEqual(run.actions, ())
                dispatch.assert_not_called()
                client.propose.assert_called_once()

    def test_second_search_is_left_unresolved_without_another_dispatch(self):
        client = Mock()
        client.propose.return_value = proposed(SEARCH)
        with patch("forgemesh.application.workflow.loop.ToolRegistry.dispatch", autospec=True) as dispatch:
            run = run_read_only(client, "Find the function.", FIXTURE)

        self.assertEqual(run.status, "unresolved")
        self.assertEqual(client.propose.call_count, 2)
        dispatch.assert_called_once()

    def test_adapter_failure_is_unresolved(self):
        client = Mock()
        client.propose.side_effect = InferenceTimeoutError("Scripted timeout")

        run = run_read_only(client, "Find the function.", FIXTURE)

        self.assertEqual(run.status, "unresolved")
        self.assertEqual(run.detail, "Scripted timeout")
        self.assertFalse(run.actions)

    def test_oversized_tool_result_is_rejected_before_reaching_the_model(self):
        client = Mock()
        client.propose.return_value = proposed(SEARCH)
        fixture = {"contacts.py": "normalize_email" + "x" * 5000}

        run = run_read_only(client, "Find the function.", fixture)

        self.assertEqual((run.status, run.stop_reason), ("rejected", "tool_rejected"))
        self.assertEqual(run.actions, ())
        client.propose.assert_called_once()
