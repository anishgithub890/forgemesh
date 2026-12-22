import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import AsyncMock, patch

from forgemesh.cli import main
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
)
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.ollama import OllamaClient


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.make_client = self.enterContext(patch("forgemesh.cli.OllamaClient"))
        self.client = self.make_client.return_value
        self.client.check_model.side_effect = lambda: load_model_registry().require(
            self.make_client.call_args.kwargs["settings"].model
        )
        self.enterContext(patch.dict(os.environ, clear=True))

    def run_cli(self, *args):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["forgemesh", *args]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            status = main()
        return status, stdout.getvalue(), stderr.getvalue()

    def test_doctor_uses_config_and_reports_readiness(self):
        os.environ.update(FORGEMESH_MODEL="qwen3:4b", FORGEMESH_TIMEOUT="3")
        status, stdout, stderr = self.run_cli("doctor")

        self.assertEqual(status, 0)
        self.assertIn("Model: qwen3:4b", stdout)
        self.assertIn("Socket timeout: 3s", stdout)
        self.assertIn("configured model is listed", stdout)
        self.assertIn("Registry status: ready", stdout)
        self.assertIn("License: Apache-2.0", stdout)
        self.assertEqual(stderr, "")
        self.client.check_model.assert_called_once_with()
        self.client.generate.assert_not_called()

    def test_doctor_explicit_model_overrides_environment(self):
        os.environ["FORGEMESH_MODEL"] = "qwen3:4b"
        status, stdout, _ = self.run_cli("doctor", "--model", "qwen3:4b-instruct")
        self.assertEqual(status, 0)
        self.assertIn("Model: qwen3:4b-instruct", stdout)
        self.assertEqual(
            self.make_client.call_args.kwargs["settings"].model, "qwen3:4b-instruct"
        )

    def test_doctor_rejects_invalid_configuration_before_connecting(self):
        os.environ["FORGEMESH_MODEL"] = "qwen3:cloud"
        status, stdout, stderr = self.run_cli("doctor")
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Unapproved model", stderr)
        self.make_client.assert_not_called()

    def test_help_lists_the_installed_commands_without_inference(self):
        status, stdout, stderr = self.run_cli("--help")

        self.assertEqual(status, 0)
        self.assertIn("ask", stdout)
        self.assertIn("doctor", stdout)
        self.assertEqual(stderr, "")
        self.make_client.assert_not_called()

    def test_ask_rejects_incompatible_options_before_inference(self):
        for invalid_options in (("--json", "--stream"), ("--async", "--structured")):
            with self.subTest(options=invalid_options):
                status, stdout, stderr = self.run_cli("ask", "Hi", *invalid_options)
                self.assertEqual(status, 2)
                self.assertEqual(stdout, "")
                self.assertIn("Invalid input or configuration", stderr)
        self.make_client.assert_not_called()

    def test_missing_model_reports_the_recovery_command_offline(self):
        self.make_client.side_effect = OllamaClient
        with patch("forgemesh.inference.ollama.HTTPConnection") as connect:
            response = connect.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"models":[{"name":"qwen3:4b-instruct"}]}'
            status, stdout, stderr = self.run_cli("doctor", "--model", "qwen3:4b-thinking")

        self.assertEqual(status, 1)
        self.assertNotIn("configured model is listed", stdout)
        self.assertIn("ollama pull qwen3:4b-thinking", stderr)
        connect.return_value.close.assert_called_once_with()

    def test_commands_report_typed_errors_on_stderr(self):
        for error_type in (
            InferenceConnectionError,
            InferenceTimeoutError,
            ModelUnavailableError,
            InvalidInferenceResponseError,
            InferenceServerError,
        ):
            for args in (("ask", "Hi", "--json"), ("doctor",)):
                with self.subTest(error=error_type, command=args[0]):
                    error = error_type("Specific backend failure")
                    self.client.generate.side_effect = error
                    self.client.check_model.side_effect = error
                    status, stdout, stderr = self.run_cli(*args)
                    self.assertEqual(status, 1)
                    self.assertIn("Specific backend failure", stderr)
                    self.assertNotIn("configured model is listed", stdout)
                    if args[0] == "ask":
                        self.assertEqual(stdout, "")

    def test_ask_keeps_json_and_fails_on_incomplete_generation(self):
        for reason, expected_status in (("stop", 0), ("length", 1)):
            with self.subTest(reason=reason):
                self.client.generate.return_value = Generation(
                    "qwen3:4b-instruct", "Hi", 2, 1, 0.1, reason
                )
                status, stdout, stderr = self.run_cli("ask", "Hi", "--json")
                self.assertEqual(status, expected_status)
                self.assertEqual(json.loads(stdout)["complete"], reason == "stop")
                self.assertEqual("Incomplete generation" in stderr, reason == "length")

    def test_stream_prints_text_once_and_reports_first_text_latency(self):
        def events():
            yield "Hello"
            self.assertEqual(sys.stdout.getvalue(), "Hello")
            yield " world"
            yield Generation("qwen3:4b-instruct", "Hello world", 3, 2, 0.25, "stop")

        self.client.stream.return_value = events()
        with patch("forgemesh.cli.time.perf_counter", side_effect=[4, 4.125]):
            status, stdout, stderr = self.run_cli("ask", "Hi", "--stream")

        self.assertEqual(status, 0)
        self.assertEqual(stdout.count("Hello world"), 1)
        self.assertIn("Time to first text: 0.125s", stdout)
        self.assertIn("Output tokens: 2", stdout)
        self.assertEqual(stderr, "")
        self.client.generate.assert_not_called()

    def test_stream_interrupt_keeps_partial_text_and_omits_final_metrics(self):
        def events():
            yield "Partial text"
            raise KeyboardInterrupt

        self.client.stream.return_value = events()
        status, stdout, stderr = self.run_cli("ask", "Hi", "--stream")

        self.assertEqual(status, 130)
        self.assertEqual(stdout, "Partial text\n")
        self.assertEqual(stderr, "ForgeMesh interrupted.\n")

    def test_stream_ending_at_output_limit_returns_failure(self):
        def events():
            yield "Partial text"
            yield Generation("qwen3:4b-instruct", "Partial text", 3, 2, 0.25, "length")

        self.client.stream.return_value = events()
        status, stdout, stderr = self.run_cli("ask", "Hi", "--stream")

        self.assertEqual(status, 1)
        self.assertEqual(stdout.count("Partial text"), 1)
        self.assertEqual(stderr, "Warning: Incomplete generation.\n")

    def test_structured_prints_validated_action(self):
        actions = (
            {"type": "finish", "summary": "A short answer"},
            {"type": "tool_call", "tool": "search_code", "args": {"query": "cache", "limit": 3}},
        )
        for action in actions:
            with self.subTest(action=action["type"]):
                message = {"action": action}
                self.client.generate.return_value = Generation(
                    "qwen3:4b-instruct", json.dumps(message), 7, 4, 0.1, "stop"
                )

                status, stdout, stderr = self.run_cli("ask", "Hi", "--structured")

                self.assertEqual(status, 0)
                self.assertEqual(json.loads(stdout), message)
                self.assertEqual(stderr, "")
                schema = self.client.generate.call_args.kwargs["schema"]
                self.assertIn("action", schema["required"])

    def test_structured_rejects_invalid_or_incomplete_model_output(self):
        finish = {"type": "finish", "summary": "Hi"}
        args = {"query": "cache", "limit": 3}
        search = {"type": "tool_call", "tool": "search_code", "args": args}
        cases = (
            ('{"action":', "stop"),
            ({"action": finish}, "length"),
            ({"action": {"type": "unknown"}}, "stop"),
            ({"action": finish, "extra": True}, "stop"),
            ({"action": {**finish, "summary": " "}}, "stop"),
            ({"action": {**search, "tool": "unknown"}}, "stop"),
            ({"action": {**search, "args": {**args, "limit": "3"}}}, "stop"),
            ({"action": {**search, "args": {**args, "limit": 11}}}, "stop"),
            ({"action": {**search, "args": {**args, "extra": True}}}, "stop"),
        )
        for payload, reason in cases:
            with self.subTest(payload=payload, reason=reason):
                content = payload if isinstance(payload, str) else json.dumps(payload)
                self.client.generate.return_value = Generation(
                    "qwen3:4b-instruct", content, 7, 4, 0.1, reason
                )

                status, stdout, stderr = self.run_cli("ask", "Hi", "--structured")

                self.assertEqual(status, 1)
                self.assertEqual(stdout, "")
                self.assertIn("ForgeMesh inference failed: Structured", stderr)

    def test_structured_rejects_blank_prompt_before_generating(self):
        status, stdout, stderr = self.run_cli("ask", " ", "--structured")

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Prompt cannot be empty", stderr)
        self.client.generate.assert_not_called()

    def test_async_mode_preserves_the_json_envelope(self):
        with patch("forgemesh.cli.AsyncOllamaClient") as make_client:
            make_client.return_value.generate = AsyncMock(return_value=Generation(
                "qwen3:4b-instruct", "Hi", 2, 1, 0.1, "stop"
            ))
            status, stdout, stderr = self.run_cli("ask", "Hi", "--async", "--json")

        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout)["content"], "Hi")
        self.assertTrue(json.loads(stdout)["complete"])
        self.assertEqual(stderr, "")
        make_client.return_value.generate.assert_awaited_once_with("Hi")
        self.make_client.assert_not_called()

    def test_async_timeout_exits_without_printing_a_result(self):
        with patch("forgemesh.cli.AsyncOllamaClient") as make_client:
            make_client.return_value.generate = AsyncMock(side_effect=InferenceTimeoutError("Timed out"))
            status, stdout, stderr = self.run_cli("ask", "Hi", "--async", "--json")

        self.assertEqual(status, 1)
        self.assertEqual(stdout, "")
        self.assertIn("Timed out", stderr)
