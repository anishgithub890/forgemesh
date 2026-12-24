import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day019_independent_tests import create_statistics_fixture
from examples.day053_planner import TASK
from examples.day058_debug_agent import scripted_failure
from examples.day059_reviewer_agent import ScriptedReviewer
from forgemesh.application.patches import propose_patch
from forgemesh.application.workflow.reviewer import ReviewRejected, review_candidate
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.repository import SnapshotError, export_snapshot
from forgemesh.verification_fixture import BASELINE_SOURCE, REPAIRED_SOURCE, SOURCE_PATH


class TestReviewerAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_statistics_fixture(repo)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths={SOURCE_PATH}))
        cls.candidate = propose_patch(cls.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})

    def setUp(self):
        self.verification = replace(scripted_failure(self.candidate), detail="private verifier log")

    def review(self, client, verification=None, candidate=None):
        return review_candidate(
            client, self.snapshot, self.candidate if candidate is None else candidate,
            self.verification if verification is None else verification, task=TASK,
        )

    def test_review_cites_base_source_and_preserves_verdict(self):
        client = Mock(spec=StructuredModelClient, wraps=ScriptedReviewer())
        report = self.review(client)
        self.assertIs(report.verification, self.verification)
        self.assertEqual(report.verification.verdict, "failed")
        finding, = report.findings
        self.assertEqual((finding.severity, finding.path, finding.start_line, finding.end_line),
                         ("info", SOURCE_PATH, 2, 2))
        self.assertEqual(finding.evidence, BASELINE_SOURCE.splitlines()[1])
        prompt = client.generate.call_args.args[0]
        self.assertIn('"verdict": "failed"', prompt)
        self.assertNotIn("private verifier log", prompt)

    def test_override_of_failed_verification_is_rejected(self):
        with self.assertRaises(ReviewRejected):
            self.review(ScriptedReviewer(override=True))
        self.assertEqual(self.verification.verdict, "failed")
        self.assertEqual(self.snapshot.read_text(SOURCE_PATH), BASELINE_SOURCE)

    def test_invalid_citations_reject_entire_review(self):
        response = ScriptedReviewer().generate("", schema={})
        for change in ({"path": "src/ghost.py"}, {"start_line": 3}, {"evidence": "invented excerpt"}):
            data = json.loads(response.content)
            data["findings"].append({**data["findings"][0], **change})
            client = Mock(spec=StructuredModelClient)
            client.generate.return_value = replace(response, content=json.dumps(data))
            with self.subTest(change=change), self.assertRaises(ReviewRejected):
                self.review(client)

    def test_mismatched_verifier_or_candidate_stops_before_model(self):
        client = Mock(spec=StructuredModelClient)
        with self.assertRaisesRegex(SnapshotError, "Verification does not match"):
            self.review(client, verification=replace(self.verification, candidate_sha256="0" * 64))
        with self.assertRaisesRegex(SnapshotError, "candidate does not match"):
            self.review(client, candidate=replace(self.candidate, base_commit="0" * 40))
        client.generate.assert_not_called()

    def test_incomplete_review_rejected(self):
        client = Mock(spec=StructuredModelClient)
        client.generate.return_value = replace(ScriptedReviewer().generate("", schema={}), finish_reason="length")
        with self.assertRaises(ReviewRejected):
            self.review(client)
