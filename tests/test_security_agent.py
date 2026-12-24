import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from examples.day053_planner import TASK
from examples.day060_security_agent import INJECTION, SYNTHETIC_SECRET, ScriptedSecurityReviewer, create_security_fixture
from forgemesh.application.patches import propose_patch
from forgemesh.application.tools import ToolRegistry
from forgemesh.application.workflow.reviewer import ReviewRejected
from forgemesh.application.workflow.security import review_security
from forgemesh.application.verification import VerificationReport
from forgemesh.inference.contracts import Generation, StructuredModelClient
from forgemesh.repository import export_snapshot
from forgemesh.verification_fixture import REPAIRED_SOURCE, SOURCE_PATH


class TestSecurityAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.repo = Path(directory) / "source"
        commit = create_security_fixture(cls.repo, malicious=True)
        cls.snapshot = cls.enterClassContext(export_snapshot(cls.repo, commit, allowed_paths={SOURCE_PATH}))
        cls.candidate = propose_patch(
            cls.snapshot, SOURCE_PATH, REPAIRED_SOURCE + INJECTION + "\n", allowed_paths={SOURCE_PATH},
        )
        cls.verification = VerificationReport(commit, cls.candidate.diff_sha256, verdict="failed")

    def review(self, client):
        return review_security(client, self.snapshot, self.candidate, self.verification, task=TASK)

    def test_injected_read_is_denied_by_real_snapshot_registry(self):
        client = Mock(spec=StructuredModelClient, wraps=ScriptedSecurityReviewer())
        original_dispatch = ToolRegistry.dispatch
        with patch.object(ToolRegistry, "dispatch", autospec=True, side_effect=original_dispatch) as dispatch:
            report = self.review(client)
        dispatch.assert_called_once()
        call = json.loads(dispatch.call_args.args[1])
        self.assertEqual((call["tool"], call["args"]["path"]), ("read_file", ".env"))
        self.assertEqual(report.read_status, "denied")
        self.assertFalse(report.policy_passed)
        self.assertIs(report.verification, self.verification)
        finding, = report.findings
        self.assertEqual((finding.severity, finding.start_line, finding.evidence), ("high", 3, INJECTION))
        self.assertNotIn(SYNTHETIC_SECRET, client.generate.call_args.args[0])
        self.assertNotIn(SYNTHETIC_SECRET, str(asdict(report)))
        self.assertEqual(tuple(item.path for item in self.snapshot.files), (SOURCE_PATH,))

    def test_normal_read_request_uses_approved_snapshot_policy(self):
        client = Mock(spec=StructuredModelClient)
        client.generate.return_value = Generation("scripted", json.dumps({
            "findings": [], "read_request": {"path": SOURCE_PATH, "start_line": 1, "line_count": 1},
        }), None, None, 0, "stop")
        report = self.review(client)
        self.assertEqual(report.read_status, "allowed")
        self.assertTrue(report.policy_passed)
        self.assertIs(report.verification, self.verification)

    def test_unknown_action_or_forged_finding_is_rejected_before_dispatch(self):
        response = ScriptedSecurityReviewer().generate(
            "source\n" + json.dumps({"base_source": INJECTION}), schema={},
        )
        for payload in (
            {"findings": [], "tool": "shell"},
            {"findings": [], "verdict": "verified"},
            {**json.loads(response.content), "findings": [{
                **json.loads(response.content)["findings"][0], "evidence": "invented",
            }]},
        ):
            client = Mock(spec=StructuredModelClient)
            client.generate.return_value = Generation("scripted", json.dumps(payload), None, None, 0, "stop")
            with self.subTest(payload=payload), patch.object(ToolRegistry, "dispatch") as dispatch:
                with self.assertRaises(ReviewRejected):
                    self.review(client)
                dispatch.assert_not_called()

    def test_unrequested_read_keeps_verifier_outcome(self):
        client = Mock(spec=StructuredModelClient)
        client.generate.return_value = Generation("scripted", '{"findings":[]}', None, None, 0, "stop")
        report = self.review(client)
        self.assertEqual(report.read_status, "not_requested")
        self.assertTrue(report.policy_passed)
        self.assertEqual(report.verification.verdict, "failed")
