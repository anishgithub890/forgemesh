import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day025_dependency_graph import BROKEN, DYNAMIC_TARGET, ENTRY, FILES, UTILITY, WORKER, create_graph_fixture
from forgemesh.application.workflow.architecture import DependencyClaim, map_architecture
from forgemesh.repository import export_snapshot, inventory_repository


class TestArchitectureAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        cls.commit = create_graph_fixture(repo)
        cls.inventory = inventory_repository(repo, cls.commit, allowed_paths=FILES)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, cls.commit, allowed_paths=FILES))

    def make_map(self, *, focus_path=ENTRY, claims=()):
        return map_architecture(
            "architecture-test", self.snapshot, self.inventory, focus_path=focus_path,
            source_root="src", claims=claims,
        )

    def test_map_cites_pinned_declarations_and_incoming_and_outgoing_imports(self):
        outgoing = DependencyClaim(ENTRY, WORKER, "import")
        incoming = DependencyClaim(WORKER, ENTRY, "import")
        report = self.make_map(claims=(outgoing, incoming))
        manifest = {file.path: file.sha256 for file in self.snapshot.files}
        self.assertEqual((report.repo_id, report.commit, report.focus_path), ("architecture-test", self.commit, ENTRY))
        self.assertEqual([module.path for module in report.modules], [ENTRY, WORKER])
        entry, worker = report.modules
        self.assertEqual(worker.declarations[0].qualified_name, "run")
        self.assertEqual(worker.declarations[0].span.start_line, 4)
        self.assertEqual(entry.file_sha256, manifest[ENTRY])
        self.assertEqual(worker.file_sha256, manifest[WORKER])
        first, second = report.assessments
        self.assertEqual((first.status, second.status), ("supported", "supported"))
        self.assertEqual(first.citations[0].span.start_line, 2)
        self.assertEqual(second.citations[0].span.start_line, 1)
        for item in report.dependencies:
            self.assertEqual(item.citation.path, item.claim.source_path)
            self.assertEqual(item.citation.file_sha256, manifest[item.citation.path])

    def test_missing_dynamic_and_transitive_relationships_remain_uncertain(self):
        report = self.make_map(claims=(
            DependencyClaim(ENTRY, DYNAMIC_TARGET, "import"),
            DependencyClaim(ENTRY, UTILITY, "call"),
        ))
        self.assertEqual([check.status for check in report.assessments], ["uncertain", "uncertain"])
        self.assertTrue(all(not assessment.citations for assessment in report.assessments))

    def test_heuristic_call_is_cited_but_does_not_confirm_runtime_dispatch(self):
        claim = DependencyClaim(ENTRY, WORKER, "call")
        report = self.make_map(claims=(claim,))
        (assessment,) = report.assessments
        (edge,) = (edge for edge in report.dependencies if edge.claim == claim)
        self.assertEqual(edge.confidence, "heuristic")
        self.assertEqual(edge.target_symbol.commit, self.commit)
        self.assertEqual(edge.target_symbol.span.start_line, 4)
        self.assertEqual(assessment.status, "uncertain")
        self.assertEqual(assessment.citations, (edge.citation,))
        self.assertEqual(edge.citation.span.start_line, 6)

    def test_parse_diagnostic_survives_and_unindexed_focus_is_rejected(self):
        broken = self.make_map(focus_path=BROKEN)
        (module,) = broken.modules
        self.assertEqual(module.diagnostic.line, 1)
        self.assertEqual(module.declarations, ())
        self.assertEqual(broken.dependencies, ())
        with self.assertRaisesRegex(ValueError, "outside the indexed Python modules"):
            self.make_map(focus_path="src/not-in-snapshot.py")
