import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from examples.day019_independent_tests import REPOSITORY_TEST, create_statistics_fixture
from examples.day053_planner import REPOSITORY_SUMMARY, TASK, ScriptedPlanner
from examples.day056_developer_agent import ScriptedDeveloper
from forgemesh.application.patches import PatchRejected, ProposePatchAction
from forgemesh.application.workflow.developer import develop_patch
from forgemesh.application.workflow.planner import plan_task
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.repository import SnapshotError, export_snapshot, inspect_repository, inventory_repository
from forgemesh.verification_fixture import BASELINE_SOURCE, SOURCE_PATH
from forgemesh.vector_index import IndexScope


class TestDeveloperAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.repo = Path(directory) / "source"
        commit = create_statistics_fixture(cls.repo)
        paths = {SOURCE_PATH, REPOSITORY_TEST}
        cls.scope = IndexScope("developer-test", commit, 1)
        inventory = inventory_repository(cls.repo, commit, allowed_paths=paths)
        cls.snapshot = cls.enterClassContext(export_snapshot(cls.repo, commit, allowed_paths=paths))
        files = chunk_python_snapshot(cls.scope.repo_id, cls.snapshot, inventory)
        index = BM25Index(cls.scope, (chunk for file in files for chunk in file.symbol_chunks))
        cls.evidence = research(cls.scope, cls.snapshot, index, query="mean")
        cls.plan = plan_task(
            ScriptedPlanner(), TASK, repository_summary=REPOSITORY_SUMMARY, allowed_paths={SOURCE_PATH},
        )

    def develop(self, client, *, plan=None, evidence=None, allowed_paths=(SOURCE_PATH,)):
        return develop_patch(
            client, self.scope, self.snapshot, self.plan if plan is None else plan,
            self.evidence if evidence is None else evidence, task=TASK, allowed_paths=allowed_paths,
        )

    def assert_source_unchanged(self):
        self.assertEqual(self.snapshot.read_text(SOURCE_PATH), BASELINE_SOURCE)
        source = inspect_repository(self.repo)
        self.assertEqual(source.head, self.scope.commit)
        self.assertFalse(source.dirty)

    def test_validated_candidate_uses_plan_and_pinned_context(self):
        client = Mock(spec=StructuredModelClient, wraps=ScriptedDeveloper())
        candidate = self.develop(client)
        self.assertEqual((candidate.base_commit, candidate.path), (self.scope.commit, SOURCE_PATH))
        self.assertEqual(candidate.base_sha256, hashlib.sha256(BASELINE_SOURCE.encode()).hexdigest())
        self.assertEqual(candidate.diff_sha256, hashlib.sha256(candidate.diff.encode()).hexdigest())
        self.assertEqual((candidate.additions, candidate.deletions), (2, 0))
        self.assert_source_unchanged()

        client.generate.assert_called_once()
        prompt = client.generate.call_args.args[0]
        self.assertIn("acceptance_checks", prompt)
        self.assertIn(TASK, prompt)
        self.assertEqual(client.generate.call_args.kwargs["schema"], ProposePatchAction.model_json_schema())
        records = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"chunk_id"')]
        self.assertTrue(records)
        self.assertEqual({row["path"] for row in records}, {SOURCE_PATH})
        self.assertTrue(all(row["commit"] == self.scope.commit for row in records))

    def test_rejects_a_target_outside_the_planned_edits_before_git_check(self):
        with patch("forgemesh.application.patches._git") as git_check:
            with self.assertRaisesRegex(PatchRejected, "outside the approved edit scope"):
                self.develop(ScriptedDeveloper(path=REPOSITORY_TEST), allowed_paths={SOURCE_PATH, REPOSITORY_TEST})
            git_check.assert_not_called()
        self.assert_source_unchanged()

    def test_rejects_diff_headers_that_escape_the_declared_target(self):
        result = ScriptedDeveloper(path=REPOSITORY_TEST).generate("", schema={})
        action = json.loads(result.content)
        action["path"] = SOURCE_PATH
        client = Mock(spec=StructuredModelClient)
        client.generate.return_value = replace(result, content=json.dumps(action))
        with self.assertRaisesRegex(PatchRejected, "headers"):
            self.develop(client)
        self.assert_source_unchanged()

    def test_plan_cannot_grant_edit_authority(self):
        plan = plan_task(
            ScriptedPlanner(proposed_path=REPOSITORY_TEST), TASK,
            repository_summary=REPOSITORY_SUMMARY, allowed_paths={SOURCE_PATH, REPOSITORY_TEST},
        )
        client = Mock(spec=StructuredModelClient)
        with self.assertRaisesRegex(PatchRejected, "outside the approved scope"):
            self.develop(client, plan=plan)
        client.generate.assert_not_called()

    def test_missing_or_stale_source_evidence_stops_before_model_call(self):
        client = Mock(spec=StructuredModelClient)
        with self.assertRaisesRegex(PatchRejected, "No planned edit"):
            self.develop(client, evidence=())
        item = next(item for item in self.evidence if item.citation.path == SOURCE_PATH)
        stale = replace(item, candidate=replace(item.candidate, chunk=replace(item.candidate.chunk, commit="0" * 40)))
        with self.assertRaisesRegex(SnapshotError, "pinned repository and commit"):
            self.develop(client, evidence=(stale,))
        client.generate.assert_not_called()

    def test_rejects_non_patch_model_fields_and_incomplete_output(self):
        result = ScriptedDeveloper().generate("", schema={})
        action = json.loads(result.content)
        client = Mock(spec=StructuredModelClient)
        for bad_result in (
            replace(result, finish_reason="length"),
            replace(result, content=json.dumps({**action, "shell": "fixture-only"})),
        ):
            with self.subTest(reason=bad_result.finish_reason):
                client.generate.return_value = bad_result
                with self.assertRaises(InvalidInferenceResponseError):
                    self.develop(client)
