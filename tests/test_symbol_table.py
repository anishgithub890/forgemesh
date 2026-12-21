import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day022_python_ast import APPROVED_PATHS
from examples.day024_symbol_table import SYMBOL_PATHS, create_symbol_fixture
from forgemesh.python_ast import index_python_snapshot
from forgemesh.python_tree_sitter import index_python_with_tree_sitter
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable


class TestSymbolTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        cls.repo = Path(directory) / "source"
        cls.commit = create_symbol_fixture(cls.repo)
        inventory = inventory_repository(cls.repo, cls.commit, allowed_paths=SYMBOL_PATHS)
        with export_snapshot(cls.repo, cls.commit, allowed_paths=SYMBOL_PATHS) as snapshot:
            cls.index = index_python_with_tree_sitter(snapshot, inventory)

    def setUp(self):
        self.table = SymbolTable("fixture", self.index)

    def test_duplicate_names_in_different_modules_keep_distinct_keys(self):
        matches = self.table.resolve_exact("outer")
        self.assertEqual([record.key.path for record in matches], ["src/other.py", "src/symbols.py"])
        self.assertEqual(len({record.key for record in matches}), 2)
        for record in matches:
            with self.subTest(path=record.key.path):
                source = next(file for file in self.index.files if file.path == record.key.path)
                self.assertEqual(record.key.repo_id, "fixture")
                self.assertEqual(record.key.commit, self.commit)
                self.assertEqual(record.file_sha256, source.sha256)
                self.assertEqual(record.key.span, record.declaration.span)
                self.assertIs(self.table.get(record.key), record)
                self.assertEqual(self.table.resolve_exact("outer", path=record.key.path), (record,))

    def test_lookup_uses_exact_lexical_name_and_path(self):
        inner, = self.table.resolve_exact("outer.inner", path="src/symbols.py")
        self.assertEqual(inner.declaration.signature, "def inner(step=1, /)")
        self.assertEqual(self.table.resolve_exact("outer.inner", path="src/other.py"), ())
        for name in ("inner", "outer.in", "Outer", "read", ""):
            with self.subTest(name=name):
                self.assertEqual(self.table.resolve_exact(name), ())
        self.assertEqual(len(self.table.records), 5)

    def test_keys_distinguish_repositories_and_revisions(self):
        before = fixture_git(self.repo, "rev-parse", "HEAD^")
        inventory = inventory_repository(self.repo, before, allowed_paths=APPROVED_PATHS)
        with export_snapshot(self.repo, before, allowed_paths=APPROVED_PATHS) as snapshot:
            previous = SymbolTable("fixture", index_python_snapshot(snapshot, inventory))
        old, = previous.resolve_exact("outer")
        current, = self.table.resolve_exact("outer", path=old.key.path)
        same_commit, = SymbolTable("other-repo", self.index).resolve_exact("outer", path=old.key.path)
        self.assertEqual(old.key.span, current.key.span)
        self.assertEqual(old.file_sha256, current.file_sha256)
        self.assertEqual(old.key.commit, before)
        self.assertEqual(replace(current.key, commit=before), old.key)
        self.assertEqual(replace(current.key, repo_id="other-repo"), same_commit.key)
        self.assertIsNone(self.table.get(old.key))
        self.assertIsNone(self.table.get(same_commit.key))

    def test_order_is_stable_when_index_entries_are_reordered(self):
        files = tuple(replace(file, symbols=file.symbols[::-1]) for file in self.index.files[::-1])
        reordered = SymbolTable("fixture", replace(self.index, files=files))
        self.assertEqual(reordered.records, self.table.records)
        self.assertEqual(reordered.resolve_exact("outer"), self.table.resolve_exact("outer"))

    def test_duplicate_key_is_rejected_instead_of_overwriting_a_record(self):
        valid = self.index.files[-1]
        duplicated = replace(valid, symbols=(valid.symbols[0], valid.symbols[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate declaration span"):
            SymbolTable("fixture", replace(self.index, files=(duplicated,)))
