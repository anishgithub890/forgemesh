"""Propose and validate an offline patch from the planner and research fixture."""

import argparse
import json
from dataclasses import asdict
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.day019_independent_tests import REPOSITORY_TEST, create_statistics_fixture
from examples.day053_planner import REPOSITORY_SUMMARY, TASK, ScriptedPlanner
from forgemesh.application.patches import PatchRejected
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.application.workflow.planner import TaskPlan, plan_task
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.contracts import Generation
from forgemesh.repository import RepositoryInventory, Snapshot, export_snapshot, inspect_repository, inventory_repository
from forgemesh.source_evidence import VerifiedEvidence
from forgemesh.verification_fixture import BASELINE_SOURCE, REPAIRED_SOURCE, SOURCE_PATH
from forgemesh.vector_index import IndexScope


class ScriptedDeveloper:
    def __init__(self, *, path: str = SOURCE_PATH, revised_text: str = REPAIRED_SOURCE):
        self.path = path
        self.revised_text = revised_text

    def generate(self, prompt: str, *, schema: dict) -> Generation:
        diff = "".join(unified_diff(
            BASELINE_SOURCE.splitlines(keepends=True), self.revised_text.splitlines(keepends=True),
            fromfile=f"a/{self.path}", tofile=f"b/{self.path}",
        ))
        action = {"type": "propose_patch", "path": self.path, "diff": diff}
        return Generation("scripted-developer", json.dumps(action), None, None, 0, "stop")


def fixture_development_inputs(
    scope: IndexScope, snapshot: Snapshot, inventory: RepositoryInventory,
) -> tuple[TaskPlan, tuple[VerifiedEvidence, ...]]:
    plan = plan_task(
        ScriptedPlanner(), TASK, repository_summary=REPOSITORY_SUMMARY, allowed_paths={SOURCE_PATH},
    )
    files = chunk_python_snapshot(scope.repo_id, snapshot, inventory)
    index = BM25Index(scope, (chunk for file in files for chunk in file.symbol_chunks))
    return plan, research(scope, snapshot, index, query="mean")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "out-of-scope"), default="normal")
    args = parser.parse_args()
    path = SOURCE_PATH if args.case == "normal" else REPOSITORY_TEST
    paths = {SOURCE_PATH, REPOSITORY_TEST}
    with TemporaryDirectory(prefix="forgemesh-developer-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=paths)
        scope = IndexScope("developer-fixture", commit, 1)
        with export_snapshot(repo, commit, allowed_paths=paths) as snapshot:
            before = {item.path: snapshot.read_text(item.path) for item in snapshot.files}
            plan, evidence = fixture_development_inputs(scope, snapshot, inventory)
            started = perf_counter()
            try:
                candidate = develop_patch(
                    ScriptedDeveloper(path=path), scope, snapshot, plan, evidence,
                    task=TASK, allowed_paths={SOURCE_PATH},
                )
            except PatchRejected as error:
                report = {"status": "rejected", "error": type(error).__name__, "detail": str(error)}
            else:
                report = {"status": "proposed", "candidate": asdict(candidate)}
            elapsed_ms = (perf_counter() - started) * 1000
            snapshot_unchanged = all(snapshot.read_text(path) == text for path, text in before.items())
            source = inspect_repository(repo)
            source_unchanged = source.head == commit and not source.dirty
    print(json.dumps({
        **report, "snapshot_unchanged": snapshot_unchanged,
        "source_unchanged": source_unchanged, "proposal_ms": round(elapsed_ms, 3),
    }, indent=2))
    expected = "proposed" if args.case == "normal" else "rejected"
    return 0 if report["status"] == expected and snapshot_unchanged and source_unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
