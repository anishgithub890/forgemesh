import json
import unittest
from unittest.mock import Mock, patch

from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceTimeoutError, InvalidInferenceResponseError
from forgemesh.inference.ollama import OllamaClient


class TestGateway(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(timeout=3, context_size=1024, max_output_tokens=64)
        self.factory = Mock()
        self.gateway = Gateway(self.settings, self.factory)
        self.adapter = self.factory.return_value

    def test_selects_approved_alias_and_preserves_normalized_usage(self):
        expected = Generation("qwen3:4b", "Hello", None, 2, 0.1, "stop")
        self.adapter.generate.return_value = expected
        result = self.gateway.generate(GenerationRequest("Hi", model_alias="qwen3:4b"))
        configured = self.factory.call_args.kwargs["settings"]
        self.assertEqual((configured.model, configured.timeout, configured.max_output_tokens), ("qwen3:4b", 3, 64))
        self.adapter.generate.assert_called_once_with("Hi")
        self.assertIs(result, expected)
        self.assertIsNone(result.input_tokens)

    def test_remote_endpoints_and_aliases_are_denied_before_adapter_creation(self):
        for endpoint in (
            "https://example.invalid", "http://127.0.0.1:11434@example.invalid", "http://localhost:11435",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "loopback"):
                self.gateway.generate(GenerationRequest("Hi", endpoint=endpoint))
        for model in ("qwen3:cloud", "registry.example.invalid/qwen3:4b"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "Unapproved model"):
                self.gateway.generate(GenerationRequest("Hi", model_alias=model))
        self.factory.assert_not_called()

    def test_invalid_prompt_and_over_budget_unicode_are_denied_before_dispatch(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            self.gateway.generate(GenerationRequest(" \n"))
        with self.assertRaisesRegex(ValueError, "input budget"):
            self.gateway.generate(GenerationRequest("é" * 465))
        self.factory.assert_not_called()
        self.adapter.generate.return_value = Generation(self.settings.model, "Hi", None, None, 0.1, "stop")
        self.gateway.generate(GenerationRequest("é" * 464))
        self.adapter.generate.assert_called_once_with("é" * 464)

    def test_rejects_unexpected_model_and_propagates_typed_errors(self):
        self.adapter.generate.return_value = Generation("qwen3:4b", "Hi", 1, 1, 0.1, "stop")
        with self.assertRaisesRegex(InvalidInferenceResponseError, "different model"):
            self.gateway.generate(GenerationRequest("Hi"))
        self.adapter.generate.side_effect = InferenceTimeoutError("Socket timed out")
        with self.assertRaisesRegex(InferenceTimeoutError, "Socket timed out"):
            self.gateway.generate(GenerationRequest("Hi"))

    def test_ollama_adapter_connects_to_loopback_and_normalizes_generation(self):
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "model": self.settings.model, "message": {"content": "Hello"}, "done": True,
                "done_reason": "stop", "prompt_eval_count": 4, "eval_count": 2,
            }).encode()
            result = Gateway(self.settings, OllamaClient).generate(GenerationRequest("Hi"))
            connect.assert_called_once_with("127.0.0.1", 11434, timeout=3)
            self.assertEqual(connection.request.call_args.args, ("POST", "/api/chat"))
            connection.close.assert_called_once()
        self.assertEqual((result.content, result.input_tokens, result.output_tokens), ("Hello", 4, 2))
        self.assertTrue(result.complete)
