import json
import unittest
from unittest.mock import Mock, patch

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.ask import parse_structured_generation
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.config import Settings
from forgemesh.inference.contracts import StructuredMessage
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    UnsupportedRuntimeCapabilityError,
)
from forgemesh.inference.ollama import OllamaRuntimeAdapter
from forgemesh.inference.model_registry import load_model_registry


class TestRuntimeAdapters(unittest.TestCase):
    def test_normalizes_buffered_fixture_and_unknown_usage(self):
        fixture = FixtureRuntime()
        gateway = Gateway(Settings(), runtime=fixture)
        result = gateway.generate(GenerationRequest("Hello"))
        self.assertEqual(gateway.runtime_metadata.capabilities, {"buffered"})
        self.assertTrue(result.complete)
        self.assertEqual(result.content, "Hello from the fixture runtime.")
        self.assertEqual((result.input_tokens, result.output_tokens), (None, None))
        self.assertEqual(fixture.dispatches, 1)

    def test_unsupported_tool_action_schema_never_reaches_runtime(self):
        fixture = FixtureRuntime()
        request = GenerationRequest("Find the source.", response_schema=StructuredMessage.model_json_schema())
        with patch.object(fixture, "generate", wraps=fixture.generate) as dispatch:
            with self.assertRaisesRegex(UnsupportedRuntimeCapabilityError, "response_schema"):
                Gateway(Settings(), runtime=fixture).generate(request)
            dispatch.assert_not_called()
        self.assertEqual(fixture.dispatches, 0)

    def test_ollama_preserves_the_tool_action_schema_over_http(self):
        action = {"action": {"type": "finish", "summary": "Hello"}}
        settings = Settings(timeout=3)
        schema = StructuredMessage.model_json_schema()
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            manifest = load_model_registry().require(settings.model)
            inventory = {"models": [{"name": manifest.alias, "digest": manifest.digest,
                                     "details": {"quantization_level": manifest.quantization}}]}
            generation = {
                "model": settings.model, "message": {"content": json.dumps(action)}, "done_reason": "stop",
            }
            response.read.side_effect = [json.dumps(data).encode() for data in (inventory, generation)]
            gateway = Gateway(settings, runtime=OllamaRuntimeAdapter())
            result = gateway.generate(GenerationRequest("Hello", response_schema=schema))
        self.assertEqual(gateway.runtime_metadata.capabilities, {"buffered", "response_schema", "stream"})
        self.assertEqual([call.args for call in connection.request.call_args_list],
                         [("GET", "/api/tags"), ("POST", "/api/chat")])
        self.assertTrue(all(call.args == ("127.0.0.1", 11434) and call.kwargs == {"timeout": 3}
                            for call in connect.call_args_list))
        self.assertEqual(json.loads(connection.request.call_args.kwargs["body"])["format"], schema)
        self.assertEqual(parse_structured_generation(result).model_dump(), action)

    def test_fixture_normalizes_backend_failures_and_malformed_text(self):
        for underlying, expected in ((TimeoutError, InferenceTimeoutError), (ConnectionError, InferenceConnectionError)):
            backend = Mock(side_effect=underlying("provider error"))
            gateway = Gateway(Settings(), runtime=FixtureRuntime(backend))
            with self.subTest(error=underlying), self.assertRaises(expected) as caught:
                gateway.generate(GenerationRequest("Hello"))
            self.assertIsInstance(caught.exception.__cause__, underlying)
        malformed = Gateway(Settings(), runtime=FixtureRuntime(Mock(return_value=" ")))
        with self.assertRaises(InvalidInferenceResponseError):
            malformed.generate(GenerationRequest("Hello"))
