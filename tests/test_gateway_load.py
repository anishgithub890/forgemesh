import unittest
from dataclasses import replace

from examples.day050_gateway_load_test import (
    P95_OVERHEAD_BUDGET_MS,
    Timing,
    measure_load,
    p95_ms,
    passes_gate,
    verify_saturation,
)
from forgemesh.application.scheduler import SingleConcurrencyScheduler


class TestGatewayLoad(unittest.TestCase):
    def test_within_capacity_completes_every_request_with_one_active_inference(self):
        row = measure_load(concurrency=3, requests=7, max_waiting=2, latency_seconds=0)
        self.assertEqual(row["requests"], 7)
        self.assertEqual(row["completed"], 7)
        self.assertEqual(row["dispatches"], 7)
        self.assertEqual(row["saturated"], 0)
        self.assertEqual(row["peak_in_flight"], 1)
        self.assertEqual(row["waiting_after"], 0)
        self.assertGreater(row["completed_per_second"], 0)
        self.assertGreaterEqual(row["gateway_overhead_p95_ms"], 0)

    def test_saturation_keeps_waiting_count_bounded_and_recovers(self):
        for limit in (0, 2):
            with self.subTest(limit=limit):
                report = verify_saturation(limit, overflow_requests=8)
                self.assertEqual(report["queue_saturated"], 8)
                self.assertEqual(report["peak_waiting"], limit)
                self.assertEqual(report["dispatches_while_full"], 0)
                self.assertEqual(report["dispatches_after_recovery"], limit + 1)
                self.assertEqual(report["waiting_after"], 0)
                self.assertTrue(report["recovered"])

    def test_p95_overhead_is_computed_after_per_request_subtraction(self):
        baseline = Timing(end_to_end=0.5, queue_wait=0.25, inference=0.125)
        timings = [baseline] * 19 + [replace(baseline, end_to_end=2)]
        self.assertEqual(p95_ms([trial.overhead for trial in timings]), 125)
        self.assertIsNone(p95_ms([]))

    def test_gate_rejects_excess_overhead_and_failed_admission(self):
        overload = verify_saturation(1, overflow_requests=2)
        row = measure_load(concurrency=1, requests=2, max_waiting=1, latency_seconds=0)
        row["gateway_overhead_p95_ms"] = 1
        self.assertTrue(passes_gate([row], overload))
        self.assertFalse(passes_gate([row], {**overload, "queue_saturated": 1}))
        row["gateway_overhead_p95_ms"] = P95_OVERHEAD_BUDGET_MS
        self.assertFalse(passes_gate([row], overload))

    def test_invalid_waiting_limits_rejected(self):
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SingleConcurrencyScheduler(max_waiting=limit)
