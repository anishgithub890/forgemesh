import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.day022_python_ast import APPROVED_PATHS, create_ast_fixture
from forgemesh.python_ast import FallbackRange, index_python_snapshot
from forgemesh.python_tree_sitter import index_python_with_tree_sitter
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository


class TestPythonTreeSitter(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        self.commit = create_ast_fixture(repo)
        self.inventory = inventory_repository(repo, self.commit, allowed_paths=APPROVED_PATHS)
        self.snapshot = self.enterContext(export_snapshot(repo, self.commit, allowed_paths=APPROVED_PATHS))

    def test_matches_builtin_names_kinds_decorators_and_spans(self):
        builtin = index_python_snapshot(self.snapshot, self.inventory)
        result = index_python_with_tree_sitter(self.snapshot, self.inventory)
        self.assertEqual(result.commit, self.commit)
        self.assertEqual(
            [(file.path, file.sha256) for file in result.files],
            [(file.path, file.sha256) for file in builtin.files],
        )
        _, valid = result.files
        self.assertIsNone(valid.diagnostic)
        self.assertEqual(valid.fallback_ranges, ())
        self.assertEqual(
            [replace(symbol, signature="") for symbol in valid.symbols],
            [replace(symbol, signature="") for symbol in builtin.files[1].symbols],
        )
        self.assertEqual(
            [symbol.signature for symbol in valid.symbols],
            [
                "def outer(value: int) -> int",
                "def inner(step=1, /)",
                "class Counter(Base, metaclass=Registry)",
                'async def read(self, *, label="café") -> str',
            ],
        )

    def test_bad_syntax_yields_diagnostic_and_approximate_windows(self):
        broken, valid = index_python_with_tree_sitter(self.snapshot, self.inventory).files
        self.assertEqual(broken.symbols, ())
        self.assertIn("expected", broken.diagnostic.message)
        self.assertEqual(broken.diagnostic.line, 1)
        self.assertEqual(broken.fallback_ranges, (FallbackRange(1, 20), FallbackRange(21, 21)))
        self.assertEqual(len(valid.symbols), 4)

    def test_incompatible_grammar_yields_diagnostics(self):
        with patch("forgemesh.python_tree_sitter.Parser", side_effect=ValueError("Incompatible language version")):
            report = index_python_with_tree_sitter(self.snapshot, self.inventory)
        self.assertEqual(len(report.files), 2)
        for file in report.files:
            with self.subTest(path=file.path):
                self.assertEqual(file.symbols, ())
                self.assertIn("incompatible", file.diagnostic.message)
                self.assertIsNone(file.diagnostic.line)
                self.assertTrue(file.fallback_ranges)

    def test_rejects_mismatched_snapshot_commit(self):
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            index_python_with_tree_sitter(self.snapshot, replace(self.inventory, commit="0" * 40))
