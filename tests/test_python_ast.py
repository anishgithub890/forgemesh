import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day022_python_ast import APPROVED_PATHS, create_ast_fixture
from forgemesh.python_ast import FallbackRange, SourceSpan, index_python_snapshot
from forgemesh.repository import SnapshotError, export_snapshot, inspect_repository, inventory_repository


class TestPythonAST(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.repo = Path(directory) / "source"
        self.commit = create_ast_fixture(self.repo)
        self.inventory = inventory_repository(self.repo, self.commit, allowed_paths=APPROVED_PATHS)
        self.snapshot = self.enterContext(export_snapshot(self.repo, self.commit, allowed_paths=APPROVED_PATHS))

    def test_index_records_qualified_declarations_and_provenance(self):
        report = index_python_snapshot(self.snapshot, self.inventory)
        self.assertEqual(report.commit, self.commit)
        self.assertEqual([file.path for file in report.files], ["src/broken.py", "src/symbols.py"])
        indexed = report.files[1]
        self.assertEqual(indexed.sha256, self.inventory.files[2].sha256)
        self.assertIsNone(indexed.diagnostic)
        self.assertEqual(indexed.fallback_ranges, ())
        self.assertEqual(
            [(symbol.qualified_name, symbol.kind, symbol.signature) for symbol in indexed.symbols],
            [
                ("outer", "function", "def outer(value: int) -> int"),
                ("outer.inner", "function", "def inner(step=1, /)"),
                ("Counter", "class", "class Counter(Base, metaclass=Registry)"),
                ("Counter.read", "async_function", "async def read(self, *, label='café') -> str"),
            ],
        )
        self.assertEqual(indexed.symbols[1].span, SourceSpan(2, 4, 3, 27))
        self.assertEqual(indexed.symbols[3].decorators, ("trace",))
        self.assertEqual(indexed.symbols[3].span, SourceSpan(8, 4, 9, 20))

    def test_malformed_python_reports_approximate_windows(self):
        broken, valid = index_python_snapshot(self.snapshot, self.inventory).files
        self.assertEqual(broken.symbols, ())
        self.assertEqual(broken.diagnostic.line, 1)
        self.assertTrue(broken.diagnostic.message)
        self.assertEqual(broken.fallback_ranges, (FallbackRange(1, 20), FallbackRange(21, 21)))
        self.assertTrue(all(window.approximate for window in broken.fallback_ranges))
        self.assertTrue(valid.symbols)

    def test_index_never_executes_source_and_preserves_utf8_columns(self):
        path = "src/future.pyi"
        line = "def café[T](item: T) -> T: ..."
        (self.repo / path).write_text(f"raise RuntimeError('must never execute')\n{line}\n", encoding="utf-8")
        fixture_git(self.repo, "add", "--", path)
        fixture_git(self.repo, "commit", "-qm", "Add annotated declaration")
        commit = inspect_repository(self.repo).head
        inventory = inventory_repository(self.repo, commit, allowed_paths={path})
        with export_snapshot(self.repo, commit, allowed_paths={path}) as snapshot:
            indexed, = index_python_snapshot(snapshot, inventory).files
        symbol, = indexed.symbols
        self.assertEqual(symbol.signature, "def café[T](item: T) -> T")
        self.assertEqual(symbol.span, SourceSpan(2, 0, 2, len(line.encode("utf-8"))))

    def test_index_rejects_mismatched_commit_or_manifest(self):
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            index_python_snapshot(self.snapshot, replace(self.inventory, commit="0" * 40))
        first, *rest = self.inventory.files
        for invalid in (replace(first, sha256="0" * 64), replace(first, path="src/unlisted.py")):
            with self.subTest(entry=invalid), self.assertRaisesRegex(SnapshotError, "snapshot manifest"):
                index_python_snapshot(self.snapshot, replace(self.inventory, files=(invalid, *rest)))

    def test_index_rejects_modified_snapshot_bytes(self):
        file = self.snapshot.root / "src/symbols.py"
        file.chmod(0o600)
        original = file.read_bytes()
        file.write_bytes(original.replace(b"outer", b"other"))
        with self.assertRaisesRegex(SnapshotError, "no longer matches"):
            index_python_snapshot(self.snapshot, self.inventory)
