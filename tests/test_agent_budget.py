import json
import unittest
from unittest.mock import Mock

from forgemesh.application.agent import LoopBudget, run_read_only
from forgemesh.application.tools import ToolRegistry
from forgemesh.application.workflow.loop import run_loop
from forgemesh.inference.contracts import Generation


SEARCH = {"type": "tool_call", "tool": "search_code", "args": {"query": "normalize_email", "limit": 1}}
FINISH = {"type": "finish", "summary": "Found it."}
FIXTURE = {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"}


def generation(action: dict, *, output_tokens: int | None = 4) -> Generation:
    return Generation("scripted", json.dumps({"action": action}), 8, output_tokens, 0.0, "stop")


class TestAgentBudget(unittest.TestCase):
    def test_finish_is_accepted_at_the_exact_step_and_token_limits(self):
        client = Mock()
        client.propose.side_effect = [generation(SEARCH), generation(FINISH)]

        run = run_read_only(client, "Find the function.", FIXTURE, budget=LoopBudget(max_tokens=24))

        self.assertEqual((run.status, run.steps, run.tokens_used), ("finished", 2, 24))
        self.assertIsNone(run.stop_reason)

    def test_repeated_reads_stop_at_step_limit_with_a_bounded_history(self):
        client = Mock()
        client.propose.return_value = generation(SEARCH)

        run = run_read_only(client, "Find the function.", FIXTURE, budget=LoopBudget(max_steps=4))

        self.assertEqual((run.status, run.stop_reason, run.steps), ("unresolved", "step_budget", 4))
        self.assertEqual(client.propose.call_count, 4)
        self.assertEqual(run.tokens_used, 48)
        self.assertEqual([action.observation.call_id for action in run.actions], ["read-1", "read-2", "read-3"])

    def test_token_limit_refuses_read_when_no_budget_remains(self):
        for max_tokens in (8, 12):
            with self.subTest(max_tokens=max_tokens):
                client = Mock()
                client.propose.return_value = generation(SEARCH)
                tools = Mock(spec=ToolRegistry)

                run = run_loop(client, "Find the function.", tools, LoopBudget(max_tokens=max_tokens))

                self.assertEqual((run.status, run.stop_reason, run.tokens_used), ("unresolved", "token_budget", 12))
                self.assertFalse(run.actions)
                client.propose.assert_called_once()
                tools.dispatch.assert_not_called()

    def test_missing_token_stats_stop_a_run_with_a_token_limit(self):
        client = Mock()
        client.propose.return_value = generation(SEARCH, output_tokens=None)
        tools = Mock(spec=ToolRegistry)

        run = run_loop(client, "Find the function.", tools, LoopBudget(max_tokens=24))

        self.assertEqual(run.stop_reason, "token_usage_unavailable")
        self.assertIsNone(run.tokens_used)
        tools.dispatch.assert_not_called()

    def test_wall_time_limit_rejects_a_late_search_before_dispatch(self):
        client = Mock()
        client.propose.return_value = generation(SEARCH)
        tools = Mock(spec=ToolRegistry)
        clock = Mock(side_effect=[10.0, 10.0, 11.0])

        run = run_loop(client, "Find the function.", tools, LoopBudget(max_seconds=1.0), clock=clock)

        self.assertEqual((run.status, run.stop_reason, run.steps), ("unresolved", "time_budget", 1))
        tools.dispatch.assert_not_called()

    def test_invalid_budget_values_are_rejected(self):
        for settings in ({"max_steps": 0}, {"max_seconds": float("inf")}, {"max_tokens": -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                LoopBudget(**settings)
