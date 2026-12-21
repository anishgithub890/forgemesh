import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from forgemesh.cli import main
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
)


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.make_client = self.enterContext(patch("forgemesh.cli.OllamaClient"))
        self.client = self.make_client.return_value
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
