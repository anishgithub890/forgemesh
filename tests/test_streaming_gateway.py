import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from examples.day044_streaming_gateway import StreamingFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StreamComplete, StreamFailure, StreamText
from forgemesh.inference.errors import (
    IncompleteGenerationError, InferenceConnectionError, InvalidInferenceResponseError,
)
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.ollama import OllamaRuntimeAdapter


class TestStreamingGateway(unittest.TestCase):
    request = GenerationRequest("Hello")

    def test_emits_chunks_and_releases_the_slot_before_terminal_success(self):
        fixture = StreamingFixture()
        scheduler = SingleConcurrencyScheduler()
        gateway = Gateway(Settings(), runtime=fixture, scheduler=scheduler)
        events = gateway.stream(self.request)
        self.assertEqual(next(events), StreamText("Hello"))
        self.assertEqual(next(events), StreamText(" world"))
        terminal = next(events)
        self.assertIsInstance(terminal, StreamComplete)
        self.assertTrue(fixture.closed)
        with scheduler.slot(timeout_seconds=0.05):
            pass
        self.assertEqual(list(events), [])

    def test_failure_after_first_chunk_is_terminal_with_no_second_dispatch(self):
        fixture = StreamingFixture(fail=True)
        first, terminal = Gateway(Settings(), runtime=fixture).stream(self.request)
        self.assertEqual(first, StreamText("Hello"))
        self.assertIsInstance(terminal, StreamFailure)
        self.assertIsInstance(terminal.error, InferenceConnectionError)
        self.assertTrue(terminal.partial)
        self.assertIsNone(terminal.generation)
        self.assertTrue(fixture.closed)
        self.assertEqual(fixture.dispatches, 1)

    def test_incomplete_and_wrong_model_have_distinct_failures(self):
        fixture = StreamingFixture()
        final = Generation(Settings().model, "Hello", 4, 2, 0.0, "length")
        cases = (
            (("Hello", final), IncompleteGenerationError, final),
            (("Hello", replace(final, model="qwen3:4b")), InvalidInferenceResponseError, None),
            (("Hello",), InvalidInferenceResponseError, None),
        )
        for source, error, record in cases:
            def events():
                yield from source

            with self.subTest(error=error), patch.object(fixture, "stream", return_value=events()):
                chunk, terminal = Gateway(Settings(), runtime=fixture).stream(self.request)
                self.assertEqual(chunk, StreamText("Hello"))
                self.assertIsInstance(terminal.error, error)
                self.assertEqual(terminal.generation, record)

    def test_disconnect_after_first_chunk_closes_ollama_connection(self):
        settings = Settings(timeout=3)
        manifest = load_model_registry().require(settings.model)
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps({"models": [{
                "name": manifest.alias, "digest": manifest.digest,
                "details": {"quantization_level": manifest.quantization},
            }]}).encode()
            response.__iter__.return_value = iter([b'{"message":{"content":"Hello"},"done":false}'])
            scheduler = SingleConcurrencyScheduler()
            gateway = Gateway(settings, runtime=OllamaRuntimeAdapter(), scheduler=scheduler)
            events = gateway.stream(self.request)
            self.assertEqual(next(events), StreamText("Hello"))
            self.assertEqual(connection.close.call_count, 1)
            events.close()
            self.assertEqual(connection.close.call_count, 2)
            self.assertEqual([call.args for call in connection.request.call_args_list],
                             [("GET", "/api/tags"), ("POST", "/api/chat")])
            with scheduler.slot(timeout_seconds=0.05):
                pass
