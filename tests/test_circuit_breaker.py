import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from examples.day042_rate_limiting import Clock
from examples.day047_circuit_breaker import FALLBACK, PRIMARY, CircuitFixture, fixture_gateway
from forgemesh.application.circuit_breaker import CircuitBreaker
from forgemesh.application.gateway import GenerationRequest
from forgemesh.application.routing import TaskKind
from forgemesh.inference.contracts import StreamComplete, StreamFailure, StreamText
from forgemesh.inference.errors import CircuitOpenError, InferenceServerError, NoRouteError


class TestCircuitBreaker(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=5, clock=self.clock)

    def record_failure(self, status=503):
        with self.assertRaises(InferenceServerError):
            with self.breaker.protect("runtime", PRIMARY):
                raise InferenceServerError("Backend failure.", status=status)

    def test_transient_threshold_and_isolation(self):
        self.record_failure()
        self.record_failure(status=400)
        with self.breaker.protect("runtime", PRIMARY):
            pass
        self.record_failure()
        self.record_failure()
        with self.assertRaises(CircuitOpenError) as caught:
            with self.breaker.protect("runtime", PRIMARY):
                self.fail("An open circuit admitted an attempt.")
        self.assertEqual(caught.exception.retry_after_seconds, 5)
        with self.breaker.protect("runtime", FALLBACK), self.breaker.protect("other", PRIMARY):
            pass

    def test_single_concurrent_probe_and_recovery(self):
        self.record_failure()
        self.record_failure()
        self.clock.now += 5
        entered = Event()
        release = Event()

        def probe():
            with self.breaker.protect("runtime", PRIMARY):
                entered.set()
                self.assertTrue(release.wait(5))

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(probe)
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(CircuitOpenError) as caught:
                    with self.breaker.protect("runtime", PRIMARY):
                        self.fail("An open circuit admitted an attempt.")
                self.assertIsNone(caught.exception.retry_after_seconds)
            finally:
                release.set()
            future.result()
        self.record_failure()
        with self.breaker.protect("runtime", PRIMARY):
            pass

    def test_failed_probe_reopens_and_cancelled_probe_releases(self):
        self.record_failure()
        self.record_failure()
        self.clock.now += 5
        self.record_failure()
        with self.assertRaises(CircuitOpenError):
            with self.breaker.protect("runtime", PRIMARY):
                self.fail("An open circuit admitted an attempt.")
        self.clock.now += 5
        with self.assertRaises(GeneratorExit):
            with self.breaker.protect("runtime", PRIMARY):
                raise GeneratorExit
        with self.breaker.protect("runtime", PRIMARY):
            pass

    def test_success_from_before_open_cannot_close_circuit(self):
        with self.breaker.protect("runtime", PRIMARY):
            self.record_failure()
            self.record_failure()
        with self.assertRaises(CircuitOpenError):
            with self.breaker.protect("runtime", PRIMARY):
                self.fail("An open circuit admitted an attempt.")


class TestGatewayCircuitBreaker(unittest.TestCase):
    def setUp(self):
        self.breaker = CircuitBreaker(failure_threshold=2)
        self.runtime = CircuitFixture()
        self.request = GenerationRequest("Say hello.", task_kind=TaskKind.CHAT)

    def trip(self, gateway):
        for _ in range(2):
            with self.assertRaises(InferenceServerError):
                gateway.generate(self.request)

    def test_open_buffered_circuit_falls_back_for_stream_before_first_text(self):
        gateway = fixture_gateway(self.runtime, self.breaker)
        self.trip(gateway)
        events = list(gateway.stream(self.request))
        self.assertIsInstance(events[0], StreamText)
        self.assertIsInstance(events[-1], StreamComplete)
        self.assertEqual(events[-1].generation.model, FALLBACK)
        self.assertEqual(self.runtime.dispatches, [PRIMARY, PRIMARY, FALLBACK])

    def test_incompatible_fallback_is_rejected_without_dispatch(self):
        gateway = fixture_gateway(self.runtime, self.breaker, compatible=False)
        self.trip(gateway)
        (failure,) = gateway.stream(self.request)
        self.assertIsInstance(failure.error, NoRouteError)
        self.assertIn("lacks stream", str(failure.error))
        self.assertEqual(self.runtime.dispatches, [PRIMARY, PRIMARY])

    def test_partial_stream_is_never_replaced_by_fallback(self):
        gateway = fixture_gateway(self.runtime, self.breaker)
        self.runtime.fail_after_text = True
        for _ in range(2):
            chunk, failure = gateway.stream(self.request)
            self.assertIsInstance(chunk, StreamText)
            self.assertIsInstance(failure, StreamFailure)
            self.assertTrue(failure.partial)
        self.assertEqual(self.runtime.dispatches, [PRIMARY, PRIMARY])

    def test_explicit_model_and_tool_requests_cannot_fall_back(self):
        gateway = fixture_gateway(self.runtime, self.breaker)
        self.trip(gateway)
        for request in (
            GenerationRequest("Say hello.", model_alias=PRIMARY, task_kind=TaskKind.CHAT),
            GenerationRequest("Say hello.", task_kind=TaskKind.CHAT, cache_policy="tool"),
        ):
            (failure,) = gateway.stream(request)
            self.assertIsInstance(failure.error, CircuitOpenError)
        with self.assertRaises(CircuitOpenError):
            gateway.generate(self.request)
        self.assertEqual(self.runtime.dispatches, [PRIMARY, PRIMARY])
