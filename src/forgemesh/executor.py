"""Execute fixed, checked-in pytest fixtures under a local sandbox profile."""

import importlib.util
import json
import math
import os
import platform
import selectors
import signal
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal, Protocol


SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
MAX_OUTPUT_BYTES = 8192
APPROVED_PROFILES = frozenset({"pytest-fixture", "pytest-timeout-fixture"})

FIXTURE_TESTS = '''\
import errno
import os
import socket
from pathlib import Path

import pytest


def test_workspace_is_readable_and_scratch_is_writable():
    assert Path("fixture.txt").read_text().splitlines() == ["synthetic fixture"]
    scratch = Path(os.environ["TMPDIR"]) / "probe.txt"
    scratch.write_text("scratch")
    assert scratch.read_text() == "scratch"


def test_outside_fixture_and_parent_credentials_are_inaccessible():
    assert "FORGEMESH_EXECUTOR_SECRET" not in os.environ
    with pytest.raises(PermissionError):
        (Path.cwd().parent / "outside-sentinel.txt").read_text()


@pytest.mark.parametrize("operation", ["bind", "connect"])
def test_loopback_network_is_denied(operation):
    with pytest.raises(OSError) as denied:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            getattr(listener, operation)(("127.0.0.1", 0))
    assert denied.value.errno in {errno.EACCES, errno.EPERM}
'''

SLOW_TEST = '''\
import time


def test_waits_for_cancellation():
    print("Slow fixture started", flush=True)
    time.sleep(30)
'''

RUNNER = '''\
import resource
import sys

resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
sys.path.append(sys.argv[1])
import pytest
raise SystemExit(pytest.main([
    "-q", "-s", "-p", "no:cacheprovider", "-p", "no:logging", "-c", "pytest.ini", "test_fixture.py",
]))
'''


class SandboxUnavailable(RuntimeError):
    """The approved fixture cannot be run with the available isolation backend."""


@dataclass(frozen=True)
class ExecutionResult:
    status: Literal["passed", "failed", "timed_out", "cancelled"]
    exit_code: int
    duration_seconds: float
    output: str
    output_truncated: bool


class SandboxExecutor(Protocol):
    def run(
        self, profile: str, *, timeout_seconds: float = 10.0, cancel: Event | None = None,
    ) -> ExecutionResult:
        ...


def _sandbox_profile(workspace: Path, scratch: Path, python: Path, runtime: Path, packages: Path) -> str:
    readable = (
        workspace, runtime, packages, Path("/System/Library"), Path("/usr/lib"),
        Path("/usr/share/icu"), Path("/usr/share/terminfo"),
    )
    subpaths = " ".join(f"(subpath {json.dumps(str(path))})" for path in readable)
    ancestors = sorted({parent for path in (workspace, runtime, packages, python) for parent in path.parents})
    metadata = " ".join(f"(literal {json.dumps(str(path))})" for path in ancestors)
    return "\n".join((
        "(version 1)",
        "(deny default)",
        "(deny network*)",
        "(allow sysctl-read)",
        f"(allow process-exec (literal {json.dumps(str(python))}))",
        f"(allow file-read-metadata {metadata})",
        '(allow file-read-data (literal "/"))',
        f'(allow file-read* {subpaths} (literal "/dev/null") (literal "/dev/urandom"))',
        f"(allow file-write* (subpath {json.dumps(str(scratch))}))",
    ))


def _run_process(
    command: list[str], workspace: Path, env: dict[str, str], timeout_seconds: float, cancel: Event | None,
) -> ExecutionResult:
    start = time.monotonic()
    deadline = start + timeout_seconds
    output = bytearray()
    truncated = False
    stopped = None
    with selectors.DefaultSelector() as selector, subprocess.Popen(
        command, cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
    ) as process:
        assert process.stdout is not None
        try:
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map() or process.poll() is None:
                if cancel is not None and cancel.is_set():
                    stopped = "cancelled"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stopped = "timed_out"
                    break
                for key, _ in selector.select(min(remaining, 0.05)):
                    chunk = os.read(key.fd, 4096)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    spare = MAX_OUTPUT_BYTES - len(output)
                    output.extend(chunk[:spare])
                    truncated |= len(chunk) > spare
        finally:
            if stopped is not None or process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            exit_code = process.wait()

    status = stopped if stopped is not None else ("passed" if exit_code == 0 else "failed")
    return ExecutionResult(
        status, exit_code, round(time.monotonic() - start, 3),
        output.decode("utf-8", errors="replace"), truncated,
    )


class MacOSFixtureExecutor:
    def run(
        self, profile: str, *, timeout_seconds: float = 10.0, cancel: Event | None = None,
    ) -> ExecutionResult:
        if profile not in APPROVED_PROFILES:
            raise ValueError("Execution profile is not approved.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Execution timeout must be positive and finite.")
        if platform.system() != "Darwin" or not SANDBOX_EXEC.is_file() or os.geteuid() == 0:
            raise SandboxUnavailable("The fixture requires macOS sandbox-exec and a non-root process.")
        if importlib.util.find_spec("pytest") is None:
            raise SandboxUnavailable("Install the locked development environment with uv sync --locked.")
        if cancel is not None and cancel.is_set():
            return ExecutionResult("cancelled", 130, 0.0, "", False)

        python = Path(sys.executable).resolve()
        runtime = Path(sys.base_prefix).resolve()
        packages = Path(sysconfig.get_path("purelib")).resolve()
        with TemporaryDirectory(prefix="forgemesh-executor-") as directory:
            root = Path(directory).resolve()
            workspace = root / "workspace"
            scratch = workspace / "scratch"
            scratch.mkdir(parents=True)
            (root / "outside-sentinel.txt").write_text("outside fixture", encoding="utf-8")
            (workspace / "fixture.txt").write_text("synthetic fixture\n", encoding="utf-8")
            (workspace / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
            (workspace / "test_fixture.py").write_text(
                SLOW_TEST if profile == "pytest-timeout-fixture" else FIXTURE_TESTS, encoding="utf-8"
            )
            (workspace / "runner.py").write_text(RUNNER, encoding="utf-8")
            command = [
                str(SANDBOX_EXEC), "-p", _sandbox_profile(workspace, scratch, python, runtime, packages),
                str(python), "-I", "-S", "-B", str(workspace / "runner.py"), str(packages),
            ]
            env = {
                "HOME": str(scratch), "TMPDIR": str(scratch), "TERM": "dumb",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            return _run_process(command, workspace, env, timeout_seconds, cancel)
