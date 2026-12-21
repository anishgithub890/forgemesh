import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day025_dependency_graph import BROKEN, DYNAMIC_TARGET, ENTRY, FILES, UTILITY, WORKER, create_graph_fixture
from forgemesh.dependency_graph import build_dependency_graph, reachable_dependencies
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository


class TestDependencyGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        cls.commit = create_graph_fixture(repo)
        cls.inventory = inventory_repository(repo, cls.commit, allowed_paths=FILES)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, cls.commit, allowed_paths=FILES))
        cls.graph = build_dependency_graph("fixture", cls.snapshot, cls.inventory, source_root="src")

    def test_static_imports_references_and_heuristic_calls_carry_provenance(self):
        self.assertEqual(self.graph.graph, {"repo_id": "fixture", "commit": self.commit})
        self.assertEqual(set(self.graph), set(FILES))
        edges = {edge["kind"]: edge for edge in self.graph[ENTRY][WORKER].values()}
        self.assertEqual(set(edges), {"import", "reference", "call"})
        self.assertEqual({kind: edge["span"].start_line for kind, edge in edges.items()}, {
            "import": 2, "reference": 3, "call": 6,
        })
        self.assertEqual(edges["import"]["confidence"], "static")
        self.assertEqual(edges["reference"]["confidence"], "syntactic")
        self.assertEqual(edges["call"]["confidence"], "heuristic")
        target = edges["call"]["target_symbol"]
        self.assertEqual(target, edges["reference"]["target_symbol"])
        self.assertEqual((target.repo_id, target.commit, target.path, target.span.start_line),
                         ("fixture", self.commit, WORKER, 4))
        util_call, = (edge for edge in self.graph[WORKER][UTILITY].values() if edge["kind"] == "call")
        self.assertEqual(util_call["target_symbol"].path, UTILITY)

    def test_cycle_terminates_and_depth_caps_transitive_paths(self):
        self.assertTrue(self.graph.has_edge(WORKER, ENTRY))
        expected = {ENTRY: 0, WORKER: 1, UTILITY: 2}
        self.assertEqual(reachable_dependencies(self.graph, ENTRY, max_depth=0), {ENTRY: 0})
        self.assertEqual(reachable_dependencies(self.graph, ENTRY, max_depth=1), {ENTRY: 0, WORKER: 1})
        self.assertEqual(reachable_dependencies(self.graph, ENTRY, max_depth=2), expected)
        self.assertEqual(reachable_dependencies(self.graph, ENTRY, max_depth=100), expected)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            reachable_dependencies(self.graph, ENTRY, max_depth=-1)

    def test_dynamic_import_creates_no_edge_and_bad_syntax_is_diagnosed(self):
        self.assertIn(DYNAMIC_TARGET, self.graph)
        self.assertEqual(self.graph.in_degree(DYNAMIC_TARGET), 0)
        self.assertEqual(self.graph.nodes[BROKEN]["diagnostic"].line, 1)
        self.assertEqual(self.graph.out_degree(BROKEN), 0)

    def test_mismatched_inventory_is_rejected(self):
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            build_dependency_graph("fixture", self.snapshot, replace(self.inventory, commit="0" * 40))
