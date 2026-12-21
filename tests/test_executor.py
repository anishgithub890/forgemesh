import os
import platform
import signal
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from unittest.mock import patch

from forgemesh.executor import MAX_OUTPUT_BYTES, SANDBOX_EXEC, MacOSFixtureExecutor, SandboxUnavailable, _run_process


class TestExecutionPolicy(unittest.TestCase):
    def test_unapproved_profile_is_rejected_before_starting_a_process(self):
        with patch("forgemesh.executor.subprocess.Popen") as launch:
            with self.assertRaisesRegex(ValueError, "profile is not approved"):
                MacOSFixtureExecutor().run("arbitrary-profile")
            launch.assert_not_called()

    def test_unavailable_backend_fails_closed(self):
        with patch("forgemesh.executor.platform.system", return_value="Linux"), patch(
            "forgemesh.executor.subprocess.Popen"
        ) as launch:
            with self.assertRaises(SandboxUnavailable):
                MacOSFixtureExecutor().run("pytest-fixture")
            launch.assert_not_called()

    def test_subprocess_output_is_bounded(self):
        with TemporaryDirectory() as directory:
            result = _run_process(
                [sys.executable, "-I", "-S", "-c", f"print('x' * {MAX_OUTPUT_BYTES * 2})"],
                Path(directory), {}, timeout_seconds=5, cancel=None,
            )
        self.assertEqual(result.status, "passed")
        self.assertTrue(result.output_truncated)
        self.assertEqual(len(result.output.encode()), MAX_OUTPUT_BYTES)


@unittest.skipUnless(
    platform.system() == "Darwin" and SANDBOX_EXEC.is_file() and os.geteuid() != 0,
    "requires the local macOS sandbox fixture backend",
)
class TestMacOSFixtureExecutor(unittest.TestCase):
    def test_pytest_fixture_denies_network_outside_file_and_inherited_environment(self):
        with patch.dict(os.environ, {"FORGEMESH_EXECUTOR_SECRET": "synthetic-secret"}):
            result = MacOSFixtureExecutor().run("pytest-fixture")

        self.assertEqual(result.status, "passed", result.output)
        self.assertIn("4 passed", result.output)
        self.assertNotIn("synthetic-secret", result.output)
        self.assertNotIn("outside fixture", result.output)

    def test_workload_is_terminated_on_timeout(self):
        result = MacOSFixtureExecutor().run("pytest-timeout-fixture", timeout_seconds=1.5)

        self.assertEqual((result.status, result.exit_code), ("timed_out", -signal.SIGKILL))

    def test_workload_is_terminated_on_cancellation(self):
        cancel = Event()
        timer = Timer(0.8, cancel.set)
        timer.start()
        try:
            result = MacOSFixtureExecutor().run("pytest-timeout-fixture", cancel=cancel)
        finally:
            timer.cancel()

        self.assertEqual((result.status, result.exit_code), ("cancelled", -signal.SIGKILL))
