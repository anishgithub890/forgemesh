import json
import unittest
from unittest.mock import Mock, patch

from examples.day037_runtime_adapters import FixtureRuntime
from examples.day042_rate_limiting import Clock
from examples.day044_streaming_gateway import StreamingFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.retry import RetryPolicy
from forgemesh.config import Settings
from forgemesh.inference.contracts import StreamComplete, StreamFailure, StreamText
from forgemesh.inference.deadline import remaining_timeout, use_deadline
from forgemesh.inference.errors import InferenceConnectionError, InferenceServerError, RequestDeadlineExceeded
from forgemesh.inference.ollama import OllamaClient


class TestTimeoutsAndRetries(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.delays = []

        def pause(delay):
            self.delays.append(delay)
            self.clock.now += delay

        self.policy = RetryPolicy(clock=self.clock, pause=pause, jitter=lambda low, high: high / 2)

    def gateway(self, runtime):
        return Gateway(Settings(), runtime=runtime, retry_policy=self.policy)

    def test_retries_transient_status_with_bounded_jitter(self):
        backend = Mock(side_effect=[
            InferenceConnectionError("offline"), InferenceServerError("busy", status=503), "Recovered",
        ])
        result = self.gateway(FixtureRuntime(backend)).generate(GenerationRequest("Hello", deadline_seconds=1))
        self.assertEqual(result.content, "Recovered")
        self.assertEqual(backend.call_count, 3)
        self.assertEqual(self.delays, [0.025, 0.05])

    def test_permanent_error_and_tool_calls_are_never_retried(self):
        for error, policy in ((InferenceServerError("bad input", status=400), None),
                              (InferenceConnectionError("failed"), "tool")):
            backend = Mock(side_effect=error)
            with self.subTest(policy=policy), self.assertRaises(type(error)):
                self.gateway(FixtureRuntime(backend)).generate(
                    GenerationRequest("Hello", deadline_seconds=1, cache_policy=policy),
                )
            backend.assert_called_once()
        self.assertEqual(self.delays, [])

    def test_backoff_that_fills_remaining_deadline_is_not_started(self):
        backend = Mock(side_effect=InferenceConnectionError("offline"))
        with self.assertRaises(RequestDeadlineExceeded):
            self.gateway(FixtureRuntime(backend)).generate(GenerationRequest("Hello", deadline_seconds=0.025))
        backend.assert_called_once()
        self.assertEqual(self.delays, [])

    def test_late_backend_result_is_not_returned(self):
        def backend(prompt):
            self.clock.now = 4
            return "Too late"

        with self.assertRaises(RequestDeadlineExceeded):
            self.gateway(FixtureRuntime(backend)).generate(GenerationRequest("Hello", deadline_seconds=1))

    def test_stream_retries_only_before_output_and_keeps_context_local(self):
        fixture = StreamingFixture()
        original = fixture.stream

        def recoverable(prompt, *, settings, schema=None):
            if not self.delays:
                raise InferenceConnectionError("pre-output")
            yield from original(prompt, settings=settings, schema=schema)

        with patch.object(fixture, "stream", side_effect=recoverable) as stream:
            events = self.gateway(fixture).stream(GenerationRequest("Hello", deadline_seconds=1))
            self.assertEqual(next(events), StreamText("Hello"))
            self.assertIsNone(remaining_timeout())
            self.assertIsInstance(list(events)[-1], StreamComplete)
            self.assertEqual(stream.call_count, 2)
        partial = StreamingFixture(fail=True)
        events = list(self.gateway(partial).stream(GenerationRequest("Hello", deadline_seconds=1)))
        self.assertIsInstance(events[-1], StreamFailure)
        self.assertTrue(events[-1].partial)
        self.assertEqual(partial.dispatches, 1)

    def test_transport_clips_socket_timeout_as_deadline_shrinks(self):
        settings = Settings(timeout=3)
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            connection.sock = Mock()
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200

            def send(*args, **kwargs):
                self.clock.now = 0.25

            def read():
                return json.dumps({
                    "model": settings.model, "message": {"content": "Hi"}, "done_reason": "stop",
                }).encode()

            connection.request.side_effect = send
            response.read.side_effect = read
            with use_deadline(self.policy.deadline(1)):
                self.assertTrue(OllamaClient(settings).generate("Hi").complete)
            connect.assert_called_once_with("127.0.0.1", 11434, timeout=1)
            self.assertEqual([call.args for call in connection.sock.settimeout.call_args_list], [(0.75,), (0.75,)])
