import json
import unittest
from contextlib import closing
from dataclasses import replace

from examples.day042_rate_limiting import Clock
from examples.day045_response_caching import CacheFixture
from examples.day049_metrics_dashboard import MetricsFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.metrics import GatewayMetrics
from forgemesh.application.response_cache import CacheScope, ResponseCache
from forgemesh.config import Settings
from forgemesh.inference.contracts import StreamComplete, StreamFailure, StreamText


class TestGatewayMetrics(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.metrics = GatewayMetrics(clock=self.clock)
        self.runtime = MetricsFixture(self.clock)
        self.gateway = Gateway(Settings(), runtime=self.runtime, metrics=self.metrics)
        self.request = GenerationRequest("private prompt /Users/private/repository")

    def rows(self):
        return {(row["model"], row["outcome"]): row for row in self.metrics.snapshot()["series"]}

    def test_stream_records_first_text_and_buffered_attempt_has_no_ttft(self):
        self.gateway.generate(self.request)
        text, terminal = self.gateway.stream(replace(self.request, model_alias="qwen3:4b"))
        self.assertIsInstance(text, StreamText)
        self.assertIsInstance(terminal, StreamComplete)

        rows = self.rows()
        buffered = rows["qwen3:4b-instruct", "complete"]
        streamed = rows["qwen3:4b", "complete"]
        self.assertEqual(buffered["inference_ttft_seconds"]["samples"], 0)
        self.assertIsNone(buffered["inference_ttft_seconds"]["p95_upper_seconds"])
        self.assertEqual(streamed["inference_ttft_seconds"]["samples"], 1)
        self.assertEqual(streamed["inference_ttft_seconds"]["p95_upper_seconds"], 0.1)
        self.assertEqual(streamed["inference_duration_seconds"]["p95_upper_seconds"], 0.25)
        self.assertEqual(streamed["queue_wait_seconds"]["samples"], 1)
        self.assertEqual(streamed["output_tokens"], 2)

    def test_cancellation_and_error_have_separate_outcomes(self):
        with closing(self.gateway.stream(self.request)) as events:
            self.assertIsInstance(next(events), StreamText)
        self.runtime.fail = True
        (terminal,) = self.gateway.stream(self.request)
        self.assertIsInstance(terminal, StreamFailure)

        rows = self.rows()
        cancelled = rows["qwen3:4b-instruct", "cancelled"]
        failed = rows["qwen3:4b-instruct", "error"]
        self.assertEqual(cancelled["inference_ttft_seconds"]["samples"], 1)
        self.assertEqual(failed["inference_ttft_seconds"]["samples"], 0)
        for row in (cancelled, failed):
            self.assertEqual(row["inference_attempts"], 1)
            self.assertIsNone(row["output_tokens"])

    def test_cache_hit_does_not_add_inference_attempt_or_tokens(self):
        cache = ResponseCache(ttl_seconds=5, max_entries=4, clock=self.clock)
        gateway = Gateway(Settings(), runtime=CacheFixture(), response_cache=cache, metrics=self.metrics)
        request = replace(
            self.request, cache_scope=CacheScope("private-owner", "private-repo", "a" * 40),
            cache_policy="read_only",
        )
        self.assertFalse(gateway.generate(request).cache_hit)
        self.assertTrue(gateway.generate(request).cache_hit)
        row = self.rows()["qwen3:4b-instruct", "complete"]
        self.assertEqual(row["inference_attempts"], 1)
        self.assertIsNone(row["output_tokens"])

    def test_snapshot_has_only_approved_labels_and_is_independent(self):
        with self.metrics.measure("/Users/private/run_id", 0) as attempt:
            self.assertIsNone(attempt)
        with self.assertRaises(ValueError):
            self.gateway.generate(replace(self.request, model_alias="/Users/private/run_id"))
        self.assertEqual(self.rows(), {})
        self.gateway.generate(self.request)
        snapshot = self.metrics.snapshot()
        encoded = json.dumps(snapshot)
        for private in ("private", "run_id", "prompt", "/Users"):
            self.assertNotIn(private, encoded)
        snapshot["series"][0]["queue_wait_seconds"]["buckets"].clear()
        self.assertEqual(sum(self.metrics.snapshot()["series"][0]["queue_wait_seconds"]["buckets"]), 1)

    def test_p95_uses_the_aggregate_distribution_and_reports_overflow(self):
        model = "qwen3:4b-instruct"
        for seconds in [0.125] * 19 + [3]:
            with self.metrics.measure(model, 0):
                self.clock.now += seconds
        row = self.rows()[model, "incomplete"]
        self.assertEqual(row["inference_duration_seconds"]["p95_upper_seconds"], 0.25)

        for _ in range(2):
            with self.metrics.measure(model, 0):
                self.clock.now += 301
        duration = self.rows()[model, "incomplete"]["inference_duration_seconds"]
        self.assertEqual(duration["samples"], 22)
        self.assertEqual(duration["buckets"][-1], 2)
        self.assertIsNone(duration["p95_upper_seconds"])
