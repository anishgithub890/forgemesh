import json
import unittest
from asyncio import CancelledError
from dataclasses import replace
from io import StringIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day019_independent_tests import create_statistics_fixture
from examples.day020_single_agent_repair import ScriptedRepairClient
from forgemesh.application.repair import repair_fixture
from forgemesh.application.tracing import LocalTracer, Stage
from forgemesh.executor import CheckResult, ExecutionResult
from forgemesh.inference.errors import InferenceConnectionError
from forgemesh.verification_fixture import ACCEPTANCE_ID, REGRESSION_ID


class TestRepairTracing(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "private-repo-path"
        create_statistics_fixture(self.repo)
        self.output = StringIO()
        self.tracer = LocalTracer(self.output, clock=count().__next__)
        self.executor = Mock()

    def run_repair(self, client):
        return repair_fixture(self.repo, "private-goal", client, self.executor, tracer=self.tracer)

    def records(self):
        return [json.loads(line) for line in self.output.getvalue().splitlines()]

    def test_verified_repair_links_stages_and_omits_payloads(self):
        baseline = ExecutionResult("failed", 1, 0.1, "private-grader-output", False, (
            CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
        ))
        candidate = replace(baseline, status="passed", exit_code=0, checks=(
            CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "passed"),
        ))
        self.executor.run.side_effect = [baseline, candidate]
        report = self.run_repair(ScriptedRepairClient())
        self.assertEqual(report.verdict, "verified")
        model, tool, retrieval, second_model, verify, root = self.records()
        self.assertEqual(
            [row["stage"] for row in self.records()],
            ["model", "tool", "retrieval", "model", "verification", "repair"],
        )
        self.assertEqual({row["run_id"] for row in self.records()}, {root["span_id"]})
        self.assertEqual(len({row["span_id"] for row in self.records()}), 6)
        self.assertIsNone(root["parent_span_id"])
        self.assertEqual(tool["parent_span_id"], retrieval["span_id"])
        for row in (model, retrieval, second_model, verify):
            self.assertEqual(row["parent_span_id"], root["span_id"])
        self.assertEqual([row["duration_seconds"] for row in self.records()], [1, 1, 3, 1, 1, 11])
        self.assertTrue(all(row["outcome"] == "success" for row in self.records()))
        for value in ("private-", "sum(values)", "search_code", "src/stats.py", report.base_commit):
            self.assertNotIn(value, self.output.getvalue())

    def test_inference_error_records_category_and_unresolved_run(self):
        client = Mock()
        client.propose.side_effect = InferenceConnectionError("private-backend-message")
        report = self.run_repair(client)
        model, root = self.records()
        self.assertEqual(report.verdict, "unresolved")
        self.assertEqual((model["outcome"], model["error_code"]), ("error", "inference_error"))
        self.assertEqual(root["outcome"], "unresolved")
        self.assertNotIn("private-backend-message", self.output.getvalue())

    def test_cancellation_closes_both_spans_and_propagates(self):
        client = Mock()
        client.propose.side_effect = CancelledError("private-cancellation")
        with self.assertRaises(CancelledError):
            self.run_repair(client)
        self.assertEqual([row["outcome"] for row in self.records()], ["cancelled", "cancelled"])
        self.assertNotIn("private-cancellation", self.output.getvalue())
        self.executor.run.assert_not_called()

    def test_closed_export_does_not_mask_cancellation(self):
        self.output.close()
        with self.assertRaises(KeyboardInterrupt):
            with self.tracer.span(Stage.MODEL):
                raise KeyboardInterrupt
        self.assertEqual(self.tracer.dropped_spans, 1)
