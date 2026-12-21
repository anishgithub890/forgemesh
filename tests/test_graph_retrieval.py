import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day025_dependency_graph import ENTRY, FILES, UTILITY, WORKER, create_graph_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.dependency_graph import build_dependency_graph
from forgemesh.graph_retrieval import MAX_NEIGHBORS, expand_symbol_neighbors
from forgemesh.python_ast import index_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable
from forgemesh.vector_index import IndexScope, IndexScopeError


def read_fixture(repo, commit, paths):
    inventory = inventory_repository(repo, commit, allowed_paths=paths)
    with export_snapshot(repo, commit, allowed_paths=paths) as snapshot:
        graph = build_dependency_graph("fixture", snapshot, inventory, source_root="src")
        table = SymbolTable("fixture", index_python_snapshot(snapshot, inventory))
        files = chunk_python_snapshot("fixture", snapshot, inventory)
    return graph, table, tuple(chunk for file in files for chunk in file.symbol_chunks)


class TestGraphRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        cls.scope = IndexScope("fixture", commit, 1)
        cls.graph, cls.table, cls.chunks = read_fixture(repo, commit, FILES)

    def search(self, symbol="run", path=WORKER, *, limit=MAX_NEIGHBORS):
        seed, = self.table.resolve_exact(symbol, path=path)
        return expand_symbol_neighbors(self.scope, seed, self.graph, self.table, self.chunks, max_neighbors=limit)

    def test_returns_typed_caller_and_dependency_with_source_evidence(self):
        scale, start = self.search()
        self.assertEqual(
            [(hit.chunk.path, hit.chunk.qualified_name, hit.edge.direction) for hit in (scale, start)],
            [(UTILITY, "scale", "outgoing"), (ENTRY, "start", "incoming")],
        )
        for hit, source, target, line in ((scale, WORKER, UTILITY, 5), (start, ENTRY, WORKER, 6)):
            with self.subTest(path=source):
                self.assertEqual((hit.edge.kind, hit.edge.confidence), ("call", "heuristic"))
                self.assertEqual((hit.edge.source_path, hit.edge.target_path, hit.edge.span.start_line),
                                 (source, target, line))
                self.assertEqual(hit.edge.target_symbol.commit, self.scope.commit)
                data = FILES[hit.chunk.path].encode()[hit.chunk.start_byte:hit.chunk.end_byte]
                self.assertEqual(hit.chunk.text.encode(), data)
                self.assertEqual(hit.chunk.text_sha256, hashlib.sha256(data).hexdigest())

    def test_cycle_does_not_expand_to_second_hop_or_include_the_seed(self):
        self.assertTrue(self.graph.has_edge(WORKER, ENTRY))
        hits = self.search("start", ENTRY)
        self.assertEqual([(hit.chunk.path, hit.chunk.qualified_name) for hit in hits], [(WORKER, "run")])
        self.assertEqual(self.search(limit=1), self.search()[:1])

    def test_deduplicates_parallel_edges_and_uses_innermost_symbol_for_references(self):
        graph = self.graph.copy()
        parallel = next(edge for edge in graph[WORKER][UTILITY].values() if edge["kind"] == "call")
        graph.add_edge(WORKER, UTILITY, **parallel)
        seed, = self.table.resolve_exact("run", path=WORKER)
        self.assertEqual(expand_symbol_neighbors(self.scope, seed, graph, self.table, self.chunks), self.search())

        with TemporaryDirectory() as directory:
            repo = Path(directory) / "source"
            create_graph_fixture(repo)
            (repo / WORKER).write_text(
                "from .util import scale\n\ndef run():\n    def inner():\n        return scale\n    return inner()\n",
                encoding="utf-8",
            )
            fixture_git(repo, "add", "--", WORKER)
            fixture_git(repo, "commit", "-qm", "Nest the utility reference")
            commit = fixture_git(repo, "rev-parse", "HEAD")
            graph, table, chunks = read_fixture(repo, commit, FILES)
            scope = replace(self.scope, commit=commit)
            outer, = table.resolve_exact("run", path=WORKER)
            inner, = table.resolve_exact("run.inner", path=WORKER)
            self.assertEqual([hit.chunk.path for hit in expand_symbol_neighbors(scope, outer, graph, table, chunks)],
                             [ENTRY])
            reference, = expand_symbol_neighbors(scope, inner, graph, table, chunks)
            self.assertEqual((reference.chunk.path, reference.edge.kind, reference.edge.confidence),
                             (UTILITY, "reference", "syntactic"))

    def test_rejects_wrong_edge_repository_and_target_commit(self):
        seed, = self.table.resolve_exact("run", path=WORKER)
        for field, value in (("repo_id", "other"), ("commit", "b" * 40), ("target_symbol", replace(seed.key, commit="b" * 40))):
            graph = self.graph.copy()
            edge = next(edge for edge in graph[WORKER][UTILITY].values() if edge["kind"] == "call")
            edge[field] = value
            with self.subTest(field=field), self.assertRaises(IndexScopeError):
                expand_symbol_neighbors(self.scope, seed, graph, self.table, self.chunks, max_neighbors=1)

    def test_high_degree_is_capped_and_ordered(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory) / "source"
            create_graph_fixture(repo)
            leaves = {f"src/graph_demo/leaf_{i:02d}.py": f"leaf_{i:02d}" for i in range(12)}
            for path in leaves:
                (repo / path).write_text("def work():\n    return 1\n", encoding="utf-8")
            imports = "".join(f"from .{name} import work as {name}\n" for name in leaves.values())
            body = "".join(f"    {name}()\n" for name in leaves.values())
            (repo / WORKER).write_text(f"{imports}\ndef run():\n{body}", encoding="utf-8")
            fixture_git(repo, "add", "--", WORKER, *leaves)
            fixture_git(repo, "commit", "-qm", "Add a high-degree declaration")
            commit = fixture_git(repo, "rev-parse", "HEAD")
            graph, table, chunks = read_fixture(repo, commit, FILES.keys() | leaves.keys())
        scope = replace(self.scope, commit=commit)
        seed, = table.resolve_exact("run", path=WORKER)
        hits = expand_symbol_neighbors(scope, seed, graph, table, reversed(chunks))
        self.assertEqual([hit.chunk.path for hit in hits], sorted(leaves)[:MAX_NEIGHBORS])
        self.assertEqual(expand_symbol_neighbors(scope, seed, graph, table, chunks, max_neighbors=2), hits[:2])
        with self.assertRaisesRegex(ValueError, "Neighbor limit"):
            expand_symbol_neighbors(scope, seed, graph, table, chunks, max_neighbors=11)
