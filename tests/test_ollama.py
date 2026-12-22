import json
import unittest
from http.client import BadStatusLine, IncompleteRead, RemoteDisconnected
from unittest.mock import patch

from forgemesh.config import Settings
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
)
from forgemesh.inference.ollama import OllamaClient
from forgemesh.inference.model_registry import load_model_registry


class TestOllamaClient(unittest.TestCase):
    def setUp(self):
        self.connect = self.enterContext(
            patch("forgemesh.inference.ollama.HTTPConnection", autospec=True)
        )
        self.settings = Settings(timeout=3, context_size=2048, max_output_tokens=64)
        self.client = OllamaClient(self.settings)
        self.connection = self.connect.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 200

    def respond(self, data):
        self.response.read.return_value = json.dumps(data).encode()

    def test_generate_sends_local_chat_request_and_normalizes_result(self):
        self.respond({
            "model": self.settings.model,
            "message": {"content": "Hello"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 2,
        })
        with patch("forgemesh.inference.ollama.time.perf_counter", side_effect=[1, 1.125]):
            result = self.client.generate("Hi")

        self.connect.assert_called_once_with("127.0.0.1", 11434, timeout=3)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/api/chat"))
        self.assertEqual(kwargs["headers"], {"Content-Type": "application/json"})
        self.assertEqual(json.loads(kwargs["body"]), {
            "model": self.settings.model,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
            "think": False,
            "options": {"num_ctx": 2048, "num_predict": 64},
        })
        self.assertEqual(result.model, self.settings.model)
        self.assertEqual(result.content, "Hello")
        self.assertEqual((result.input_tokens, result.output_tokens), (7, 2))
        self.assertEqual(result.duration_seconds, 0.125)
        self.assertTrue(result.complete)
        self.connection.close.assert_called_once_with()

    def test_truncated_generation_and_optional_metadata(self):
        self.respond({
            "model": self.settings.model,
            "message": {"content": ""},
            "done": True,
            "done_reason": "length",
        })
        result = self.client.generate("Hi")

        self.assertFalse(result.complete)
        self.assertEqual(result.finish_reason, "length")
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)

    def test_generate_accepts_prompt_at_estimated_input_budget(self):
        self.respond({"model": self.settings.model, "message": {"content": "Hello"}})
        # 488 four-byte characters plus 32 chat tokens and 64 output tokens.
        self.client.generate("🙂" * 488)

        self.connection.request.assert_called_once()

    def test_structured_generation_sends_the_schema_without_streaming(self):
        self.respond({"model": self.settings.model, "message": {"content": "{}"}})
        schema = {"type": "object"}
        self.client.generate("Hi", schema=schema)

        request = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(request["format"], schema)
        self.assertIs(request["stream"], False)
        self.assertEqual(request["options"]["temperature"], 0)

    def test_generate_rejects_oversized_unicode_prompt_before_connecting(self):
        with self.assertRaisesRegex(ValueError, "estimated 1988 tokens.*1984 available"):
            self.client.generate("🙂" * 489)

        self.connect.assert_not_called()

    def test_stream_yields_fragments_then_final_metrics(self):
        events = [
            {"message": {"content": ""}, "done": False},
            {"message": {"content": "Hello"}, "done": False},
            {"message": {"content": " 👋"}, "done": True, "done_reason": "stop",
             "model": self.settings.model, "prompt_eval_count": 7, "eval_count": 3},
        ]
        self.response.__iter__.return_value = [json.dumps(event).encode() for event in events]
        with patch("forgemesh.inference.ollama.time.perf_counter", side_effect=[1, 1.125]):
            first, second, result = list(self.client.stream("Hi"))

        self.assertEqual((first, second, result.content), ("Hello", " 👋", "Hello 👋"))
        self.assertTrue(result.complete)
        self.assertEqual((result.input_tokens, result.output_tokens, result.duration_seconds), (7, 3, 0.125))
        request = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertIs(request["stream"], True)
        self.assertEqual(request["options"], {"num_ctx": 2048, "num_predict": 64})
        self.response.read.assert_not_called()
        self.connection.close.assert_called_once_with()

    def test_stream_reports_error_or_premature_end_after_text(self):
        for remaining, error_type in (
            ([], InvalidInferenceResponseError),
            ([b"{"], InvalidInferenceResponseError),
            ([b'{"error":"server stopped"}'], InferenceServerError),
        ):
            with self.subTest(remaining=remaining):
                self.connection.close.reset_mock()
                self.response.__iter__.return_value = [
                    b'{"message":{"content":"Partial"},"done":false}', *remaining
                ]
                stream = self.client.stream("Hi")
                self.assertEqual(next(stream), "Partial")
                with self.assertRaises(error_type):
                    next(stream)
                self.connection.close.assert_called_once_with()

    def test_closing_stream_releases_the_connection_without_waiting_for_final_event(self):
        self.response.__iter__.return_value = [b'{"message":{"content":"Partial"},"done":false}']
        stream = self.client.stream("Hi")
        self.assertEqual(next(stream), "Partial")
        self.connection.close.assert_not_called()

        stream.close()

        self.connection.close.assert_called_once_with()

    def test_connect_failure_and_disconnect(self):
        for cause in (ConnectionRefusedError(), RemoteDisconnected()):
            with self.subTest(cause=type(cause)):
                self.connection.request.side_effect = cause
                self.connection.close.reset_mock()
                with self.assertRaises(InferenceConnectionError) as caught:
                    self.client.generate("Hi")
                self.assertIsInstance(caught.exception, InferenceError)
                self.assertIs(caught.exception.__cause__, cause)
                self.connection.close.assert_called_once_with()

    def test_timeout_classified_at_request_headers_and_body(self):
        for operation in (self.connection.request, self.connection.getresponse, self.response.read):
            with self.subTest(operation=operation):
                operation.side_effect = TimeoutError()
                self.connection.close.reset_mock()
                try:
                    with self.assertRaisesRegex(InferenceTimeoutError, "3s"):
                        self.client.generate("Hi")
                    self.connection.close.assert_called_once_with()
                finally:
                    operation.side_effect = None

    def test_chat_404_is_model_unavailable(self):
        self.response.status = 404
        with self.assertRaisesRegex(ModelUnavailableError, self.settings.model):
            self.client.generate("Hi")
        self.connection.close.assert_called_once_with()

    def test_other_http_errors(self):
        self.response.status = 503
        with self.assertRaisesRegex(InferenceServerError, "503"):
            self.client.generate("Hi")

        self.response.status = 404
        with self.assertRaisesRegex(InferenceServerError, "404"):
            self.client.check_model()

    def test_invalid_http_response(self):
        self.connection.getresponse.side_effect = BadStatusLine("invalid")
        with self.assertRaises(InvalidInferenceResponseError):
            self.client.generate("Hi")
        self.connection.close.assert_called_once_with()

    def test_truncated_http_body(self):
        self.response.read.side_effect = IncompleteRead(b"{", 10)
        with self.assertRaises(InvalidInferenceResponseError):
            self.client.generate("Hi")
        self.connection.close.assert_called_once_with()

    def test_invalid_json_and_encoding(self):
        for body in (b"{", b"\xff"):
            with self.subTest(body=body):
                self.response.read.return_value = body
                self.connection.close.reset_mock()
                with self.assertRaises(InvalidInferenceResponseError):
                    self.client.generate("Hi")
                self.connection.close.assert_called_once_with()

    def test_invalid_chat_schema(self):
        valid = {"model": self.settings.model, "message": {"content": "Hello"}}
        invalid = (
            None,
            [],
            {},
            {**valid, "error": "runtime error"},
            {**valid, "model": 4},
            {**valid, "message": []},
            {**valid, "message": {"content": None}},
            {**valid, "done": False},
            {**valid, "done_reason": 1},
            {**valid, "prompt_eval_count": -1},
            {**valid, "eval_count": True},
            {**valid, "done_reason": "stop", "message": {"content": " "}},
        )
        for body in invalid:
            with self.subTest(body=body):
                self.respond(body)
                with self.assertRaises(InvalidInferenceResponseError):
                    self.client.generate("Hi")

    def test_check_model_only_reads_inventory(self):
        manifest = load_model_registry().require(self.settings.model)
        self.respond({"models": [{
            "name": self.settings.model, "digest": manifest.digest,
            "details": {"quantization_level": manifest.quantization},
        }]})
        self.assertEqual(self.client.check_model(), manifest)

        self.connection.request.assert_called_once_with(
            "GET", "/api/tags", body=None, headers={}
        )
        self.connection.close.assert_called_once_with()

    def test_check_model_requires_exact_configured_tag(self):
        for models in ([], [{"name": "qwen3:4b"}]):
            with self.subTest(models=models):
                self.respond({"models": models})
                with self.assertRaises(ModelUnavailableError):
                    self.client.check_model()

    def test_check_model_rejects_invalid_inventory(self):
        for data in ({}, {"models": None}, {"models": [None]}, {"models": [{"name": 4}]}):
            with self.subTest(data=data):
                self.respond(data)
                with self.assertRaises(InvalidInferenceResponseError):
                    self.client.check_model()
