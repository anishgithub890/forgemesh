"""Inject runtime, grader and checkpoint failures into local recovery fixtures."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import create_statistics_fixture
from examples.day037_runtime_adapters import FixtureRuntime
from examples.day042_rate_limiting import Clock
from examples.day061_checkpointing import perform_action, resume_fixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.patches import propose_patch
from forgemesh.application.retry import RetryPolicy
from forgemesh.application.verification import verify_fixture_candidate
from forgemesh.application.workflow.checkpointing import CheckpointCorrupt, CheckpointStore
from forgemesh.config import Settings
from forgemesh.executor import CheckResult, ExecutionResult
from forgemesh.inference.errors import InferenceError
from forgemesh.repository import export_snapshot, inspect_repository
from forgemesh.verification_fixture import ACCEPTANCE_ID, REGRESSION_ID, REPAIRED_SOURCE, SOURCE_PATH


def runtime_case(*, retries: int, persistent: bool = False, timeout: bool = False) -> dict:
    clock = Clock()
    calls = 0

    def backend(_prompt):
        nonlocal calls
        calls += 1
        if persistent or calls == 1:
            if timeout:
                raise TimeoutError("Injected backend timeout.")
            raise ConnectionError("Injected stopped runtime.")
        return "Fixture runtime recovered."

    def pause(seconds):
        clock.now += seconds

    runtime = FixtureRuntime(backend)
    retry = RetryPolicy(max_attempts=retries, clock=clock, pause=pause, jitter=lambda low, high: high)
    gateway = Gateway(Settings(), runtime=runtime, retry_policy=retry)
    started = perf_counter()
    try:
        gateway.generate(GenerationRequest("Say hello.", deadline_seconds=0.01 if timeout else 1))
    except InferenceError as error:
        result = {"status": "unresolved", "error": type(error).__name__}
    else:
        result = {"status": "recovered"}
    return {
        **result, "dispatches": runtime.dispatches, "simulated_backoff_seconds": clock.now,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }


class FailedProfileExecutor:
    def __init__(self):
        self.calls = []

    def run(self, profile, *, timeout_seconds=10, cancel=None):
        self.calls.append(profile)
        return ExecutionResult("failed", 1, 0, "Synthetic failed check", False, (
            CheckResult(REGRESSION_ID, "passed"), CheckResult(ACCEPTANCE_ID, "failed"),
        ))


def profile_case() -> dict:
    with TemporaryDirectory(prefix="forgemesh-failed-profile-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
            candidate = propose_patch(snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})
            executor = FailedProfileExecutor()
            started = perf_counter()
            report = verify_fixture_candidate(snapshot, candidate, executor)
            elapsed_ms = (perf_counter() - started) * 1000
        source = inspect_repository(repo)
    return {
        "status": "verified" if report.verdict == "verified" else "unresolved",
        "verdict": report.verdict, "profile_calls": len(executor.calls),
        "failed_checks": report.candidate.failure_ids if report.candidate else (),
        "source_unchanged": source.head == commit and not source.dirty,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def checkpoint_case(*, corrupted: bool) -> dict:
    with TemporaryDirectory(prefix="forgemesh-recovery-checkpoint-") as directory:
        root = Path(directory)
        receipts = root / "receipts"
        receipts.mkdir()
        database = root / "checkpoints.sqlite"
        store = CheckpointStore(database)
        state = store.create("recovery-run", "fixture", "a" * 40)
        intent = store.begin_action(state, "research")
        receipt = perform_action(intent, receipts)
        if corrupted:
            store.complete_action(intent, receipt)
            with sqlite3.connect(database) as db:
                db.execute("UPDATE checkpoint_runs SET completed_actions = 0 WHERE run_id = ?", (state.run_id,))

        started = perf_counter()
        reopened = CheckpointStore(database)
        try:
            saved = reopened.load(state.run_id, repo_id=state.repo_id, base_commit=state.base_commit)
            resumed = resume_fixture(reopened, saved, receipts)
        except CheckpointCorrupt as error:
            report = {"status": "unresolved", "error": type(error).__name__, "detail": str(error)}
        else:
            report = {"status": resumed.stage, "completed_actions": resumed.completed_actions}
        elapsed_ms = (perf_counter() - started) * 1000
        report["external_receipts"] = len(list(receipts.iterdir()))
        report["events"] = [event.kind for event in reopened.events(state.run_id)]
        report["elapsed_ms"] = round(elapsed_ms, 3)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "runtime", "profile", "checkpoint"), default="all")
    args = parser.parse_args()
    results = {}
    passed = True
    if args.case in ("all", "runtime"):
        baseline = runtime_case(retries=1)
        recovered = runtime_case(retries=3)
        persistent = runtime_case(retries=3, persistent=True)
        timeout = runtime_case(retries=3, timeout=True)
        results["runtime"] = {"baseline": baseline, "recovered": recovered, "persistent": persistent, "timeout": timeout}
        passed &= (
            baseline["status"] == "unresolved" and baseline["dispatches"] == 1
            and recovered["status"] == "recovered" and recovered["dispatches"] == 2
            and persistent["status"] == "unresolved" and persistent["dispatches"] == 3
            and timeout["status"] == "unresolved" and timeout["dispatches"] == 1
        )
    if args.case in ("all", "profile"):
        profile = profile_case()
        results["profile"] = profile
        passed &= profile["verdict"] == "failed" and profile["source_unchanged"]
    if args.case in ("all", "checkpoint"):
        corrupted = checkpoint_case(corrupted=True)
        recovered = checkpoint_case(corrupted=False)
        results["checkpoint"] = {"corrupted": corrupted, "confirmed_receipt": recovered}
        passed &= (
            corrupted["status"] == "unresolved" and corrupted["external_receipts"] == 1
            and recovered["status"] == "finished" and recovered["external_receipts"] == 2
        )
    print(json.dumps({"experiment": "EXP-005", "fixture_gate_passed": passed, **results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
