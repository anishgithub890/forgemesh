"""Compare single-agent and role-based repair with equal local trial budgets."""

import argparse
import json
import platform
import resource
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from examples.day019_independent_tests import create_statistics_fixture
from examples.day020_single_agent_repair import ScriptedRepairClient
from examples.day053_planner import REPOSITORY_SUMMARY, TASK, ScriptedPlanner
from examples.day056_developer_agent import ScriptedDeveloper
from examples.day059_reviewer_agent import ScriptedReviewer
from forgemesh.application.repair import RepairContext, RepairMessage, repair_fixture
from forgemesh.application.verification import VerificationReport, verify_fixture_candidate
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.application.workflow.evaluation import EvaluationBudget, TrialMeter, TrialResult, choose_workflow, summarize_trials
from forgemesh.application.workflow.planner import plan_task
from forgemesh.application.workflow.research import research
from forgemesh.application.workflow.reviewer import review_candidate
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.config import Settings
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.ollama import OllamaClient
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import REGRESSION_ID, SOURCE_PATH
from forgemesh.vector_index import IndexScope


class MeteredClient:
    def __init__(self, client: StructuredModelClient, meter: TrialMeter):
        self.client = client
        self.meter = meter

    def generate(self, prompt: str, *, schema: dict):
        return self.meter.generate(self.client, prompt, schema=schema)


class ScriptedBaseline:
    def generate(self, prompt: str, *, schema: dict):
        context = RepairContext(**json.loads(prompt.splitlines()[-1]))
        return ScriptedRepairClient().propose(context)


class BaselineClient:
    def __init__(self, client: MeteredClient):
        self.client = client

    def propose(self, context: RepairContext):
        prompt = (
            REPOSITORY_SUMMARY + "\nFirst search for the source expression that handles mean. "
            "After receiving the observation, propose one unified patch for src/stats.py. "
            "Use a/ and b/ headers, complete hunk lines, and a trailing newline.\n"
            + json.dumps(asdict(context))
        )
        return self.client.generate(prompt, schema=RepairMessage.model_json_schema())


class MeteredExecutor:
    def __init__(self, meter: TrialMeter):
        self.meter = meter
        self.executor = MacOSFixtureExecutor()

    def run(self, profile, *, timeout_seconds=10.0, cancel=None):
        return self.executor.run(profile, timeout_seconds=min(timeout_seconds, self.meter.deadline.remaining()),
                                 cancel=cancel)


def run_trial(repo: Path, commit: str, condition: str, pair: int, live: OllamaClient | None) -> TrialResult:
    budget = EvaluationBudget()
    meter = TrialMeter(budget, scripted=live is None)
    started = monotonic()
    executor = MeteredExecutor(meter)
    verification: VerificationReport | None = None
    candidate_hash = None
    findings = None
    failure = None

    def client(scripted):
        return MeteredClient(scripted if live is None else live, meter)

    try:
        if condition == "baseline":
            report = repair_fixture(repo, TASK, BaselineClient(client(ScriptedBaseline())), executor)
            verification = report.verification
            if report.candidate is not None:
                candidate_hash = report.candidate.diff_sha256
            if report.verdict != "verified":
                failure = report.detail
        else:
            scope = IndexScope("evaluation-fixture", commit, 1)
            inventory = inventory_repository(repo, commit, allowed_paths={SOURCE_PATH})
            with export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}) as snapshot:
                plan = plan_task(client(ScriptedPlanner()), TASK, repository_summary=REPOSITORY_SUMMARY,
                                 allowed_paths={SOURCE_PATH})
                files = chunk_python_snapshot(scope.repo_id, snapshot, inventory)
                index = BM25Index(scope, (chunk for file in files for chunk in file.symbol_chunks))
                evidence = research(scope, snapshot, index, query="mean")
                candidate = develop_patch(client(ScriptedDeveloper()), scope, snapshot, plan, evidence,
                                          task=TASK, allowed_paths={SOURCE_PATH}, window=8192)
                candidate_hash = candidate.diff_sha256
                verification = verify_fixture_candidate(snapshot, candidate, executor)
                review = review_candidate(client(ScriptedReviewer()), snapshot, candidate, verification, task=TASK)
                findings = len(review.findings)
                if verification.verdict != "verified":
                    failure = verification.detail
        meter.deadline.remaining()
    except (InferenceError, ValueError) as error:
        failure = str(error)

    source = inspect_repository(repo)
    unchanged = source.head == commit and not source.dirty
    elapsed = monotonic() - started
    if elapsed > budget.max_seconds:
        failure = "Trial wall-time budget exhausted."
    solved = unchanged and failure is None and verification is not None and verification.verdict == "verified"
    regression = None
    if verification is not None and verification.candidate is not None:
        regression = next((check.outcome != "passed" for check in (verification.candidate.checks or ())
                           if check.test_id == REGRESSION_ID), None)
    return TrialResult(
        condition, pair, commit, solved, unchanged, elapsed, meter.model_calls,
        meter.input_tokens, meter.output_tokens, candidate_hash, regression, findings, failure,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use local Qwen instead of scripted fixture responses")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("Repetitions must be positive.")
    live = OllamaClient(Settings(context_size=8192, max_output_tokens=512, timeout=60)) if args.live else None
    manifest = live.check_model() if live is not None else None
    rows = []
    with TemporaryDirectory(prefix="forgemesh-eval-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        for pair in range(args.repetitions):
            order = ("baseline", "roles") if pair % 2 == 0 else ("roles", "baseline")
            for condition in order:
                row = run_trial(repo, commit, condition, pair, live)
                rows.append(row)
                print(json.dumps(asdict(row)), flush=True)
    baseline = [row for row in rows if row.condition == "baseline"]
    roles = [row for row in rows if row.condition == "roles"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "experiment": "EXP-003",
        "model": manifest.alias if manifest else "scripted",
        "model_digest": manifest.digest if manifest else None,
        "budget": asdict(EvaluationBudget()),
        "candidate_attempt_limit": 1,
        "token_measurement": "backend counts" if live else "conservative fixture estimates",
        "baseline": summarize_trials(baseline),
        "roles": summarize_trials(roles),
        "decision": choose_workflow(baseline, roles),
        "harness_peak_rss_mib": round(rss / (1024 ** 2 if platform.system() == "Darwin" else 1024), 2),
    }, indent=2))
    return 0 if all(row.source_unchanged for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
