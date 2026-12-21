import json
import unittest
from unittest.mock import patch

from examples.day009_model_benchmark import SUITE, evaluate, run
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation


class TestModelBenchmark(unittest.TestCase):
    def test_valid_action_with_missing_runtime_stats_preserves_nulls(self):
        expected = SUITE[0][2]
        result = Generation(
            "qwen3:4b-instruct", json.dumps({"action": expected}), None, None, 0.5, "stop"
        )

        record = evaluate(result, expected)

        self.assertTrue(record["schema_valid"])
        self.assertTrue(record["task_success"])
        self.assertIsNone(record["input_tokens"])
        self.assertIsNone(record["output_tokens"])
        self.assertIsNone(record["decode_tokens_per_second"])

    def test_valid_schema_does_not_count_as_task_success_by_itself(self):
        result = Generation(
            "qwen3:4b-instruct", '{"action":{"type":"finish","summary":"lambda"}}',
            16, 12, 0.75, "stop", decode_duration_ns=500_000_000,
        )

        record = evaluate(result, SUITE[0][2])

        self.assertTrue(record["schema_valid"])
        self.assertFalse(record["task_success"])
        self.assertEqual(record["decode_tokens_per_second"], 24.0)
        self.assertNotIn("decode_duration_ns", result.json_payload())

    def test_quick_run_reports_cold_warm_and_quality_separately(self):
        runner = {"context_tokens": 4096}

        def sample(_client, _task, phase, _attempt):
            return {
                "phase": phase, "schema_valid": True, "task_success": True,
                "elapsed_seconds": {"cold": 3.0, "warm": 0.5, "quality": 1.0}[phase],
            }

        with (
            patch("examples.day009_model_benchmark.model_manifest", return_value={"record": "manifest"}),
            patch("examples.day009_model_benchmark.local_metadata") as metadata,
            patch("examples.day009_model_benchmark.runner_snapshot", side_effect=[None, *([runner] * 7)]),
            patch("examples.day009_model_benchmark.measure", side_effect=sample),
            patch("examples.day009_model_benchmark.emit") as emit,
        ):
            status = run(Settings(), quick=True)

        self.assertEqual(status, 0)
        metadata.assert_called_once()
        self.assertEqual(metadata.call_args.args[2]["keep_alive"], 0)
        summary = emit.call_args.args[0]
        self.assertEqual(summary["cold"]["median_valid_elapsed_seconds"], 3.0)
        self.assertEqual(summary["warm"]["median_valid_elapsed_seconds"], 0.5)
        self.assertEqual(summary["quality"]["attempts"], 2)
