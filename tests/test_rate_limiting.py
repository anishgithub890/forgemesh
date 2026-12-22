import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

from examples.day037_runtime_adapters import FixtureRuntime
from examples.day042_rate_limiting import Clock, MeasuredFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.rate_limit import TokenBucket
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import Settings
from forgemesh.inference.errors import InferenceConnectionError, QueueDeadlineExceeded, RateLimitExceeded
from forgemesh.inference.token_budget import estimate_prompt_tokens, estimate_schema_tokens


class TestRateLimiting(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()

    def test_refill_respects_capacity_and_backward_clock_high_water_mark(self):
        self.clock.now = 10
        bucket = TokenBucket(10, 2, clock=self.clock)
        bucket.reserve(10)
        for now, available in ((8, 0), (9, 0), (10, 0), (10.5, 1), (30, 10)):
            with self.subTest(now=now):
                self.clock.now = now
                self.assertEqual(bucket.available_tokens, available)

    def test_concurrent_reservations_cannot_overspend(self):
        bucket = TokenBucket(10, 0, clock=self.clock)
        barrier = Barrier(8)

        def attempt(_):
            barrier.wait(timeout=5)
            try:
                bucket.reserve(3)
            except RateLimitExceeded:
                return False
            return True

        with ThreadPoolExecutor(max_workers=8) as workers:
            self.assertEqual(sum(workers.map(attempt, range(8))), 3)
        self.assertEqual(bucket.available_tokens, 1)

    def test_settlement_refunds_once_and_overruns_are_paid_by_refill(self):
        bucket = TokenBucket(10, 2, clock=self.clock)
        settle = bucket.reserve(6)
        settle(4)
        self.assertEqual(bucket.available_tokens, 6)
        with self.assertRaisesRegex(ValueError, "already been settled"):
            settle(0)
        bucket.reserve(6)(8)
        with self.assertRaises(RateLimitExceeded) as denied:
            bucket.reserve(1)
        self.assertEqual(denied.exception.retry_after_seconds, 1.5)
        self.clock.now += 1.5
        bucket.reserve(1)
        with self.assertRaises(RateLimitExceeded) as oversized:
            bucket.reserve(11)
        self.assertIsNone(oversized.exception.retry_after_seconds)

    def test_gateway_settles_known_usage_and_denies_before_dispatch(self):
        bucket = TokenBucket(64, 10, clock=self.clock)
        runtime = MeasuredFixture()
        gateway = Gateway(Settings(max_output_tokens=16), runtime=runtime, token_bucket=bucket)
        request = GenerationRequest("Hello")
        gateway.generate(request)
        with self.assertRaises(RateLimitExceeded) as denied:
            gateway.generate(request)
        self.assertEqual((denied.exception.requested_tokens, denied.exception.available_tokens), (53, 47))
        self.assertAlmostEqual(denied.exception.retry_after_seconds, 0.6)
        self.assertEqual(runtime.dispatches, 1)
        self.clock.now = 1
        gateway.generate(request)
        self.assertEqual(runtime.dispatches, 2)

    def test_gateway_reserves_schema_and_conservatively_charges_unknown_usage(self):
        settings = Settings(max_output_tokens=16)
        schema = {"type": "object"}
        cost = estimate_prompt_tokens("Hello") + estimate_schema_tokens(schema) + settings.max_output_tokens
        bucket = TokenBucket(cost - 1, 0, clock=self.clock)
        runtime = Mock()
        runtime.metadata.capabilities = frozenset({"buffered", "response_schema"})
        with self.assertRaises(RateLimitExceeded):
            Gateway(settings, runtime=runtime, token_bucket=bucket).generate(
                GenerationRequest("Hello", response_schema=schema),
            )
        runtime.generate.assert_not_called()
        bucket = TokenBucket(64, 0, clock=self.clock)
        gateway = Gateway(settings, runtime=FixtureRuntime(), token_bucket=bucket)
        gateway.generate(GenerationRequest("Hello"))
        self.assertEqual(bucket.available_tokens, 11)

    def test_queue_expiry_refunds_but_dispatched_backend_failure_keeps_reservation(self):
        bucket = TokenBucket(64, 0, clock=self.clock)
        scheduler = SingleConcurrencyScheduler()
        runtime = FixtureRuntime(Mock(side_effect=ConnectionError("Fixture transport failed")))
        gateway = Gateway(Settings(max_output_tokens=16), runtime=runtime, scheduler=scheduler, token_bucket=bucket)
        with scheduler.slot(), self.assertRaises(QueueDeadlineExceeded):
            gateway.generate(GenerationRequest("Hello", queue_timeout_seconds=0.01))
        self.assertEqual(bucket.available_tokens, 64)
        self.assertEqual(runtime.dispatches, 0)
        with self.assertRaises(InferenceConnectionError):
            gateway.generate(GenerationRequest("Hello"))
        self.assertEqual(bucket.available_tokens, 11)
