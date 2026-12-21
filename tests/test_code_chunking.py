import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day026_code_chunking import BROKEN, PATHS, VALID, create_chunk_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository


class TestCodeChunking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        cls.commit = create_chunk_fixture(repo)
        cls.inventory = inventory_repository(repo, cls.commit, allowed_paths=PATHS)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, cls.commit, allowed_paths=PATHS))

    def chunk(self, *, max_lines=4, overlap=1, repo_id="fixture"):
        return chunk_python_snapshot(repo_id, self.snapshot, self.inventory, max_lines=max_lines, overlap=overlap)

    def test_declaration_chunks_respect_statements_and_keep_signatures(self):
        _, valid = self.chunk()
        self.assertEqual(valid.path, VALID)
        self.assertIsNone(valid.diagnostic)
        self.assertEqual(
            [(chunk.start_line, chunk.end_line) for chunk in valid.line_chunks],
            [(1, 4), (4, 7), (7, 10), (10, 13), (13, 15)],
        )
        large = [chunk for chunk in valid.symbol_chunks if chunk.qualified_name == "café"]
        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in large], [(2, 4), (5, 8), (9, 12)])
        self.assertIn('Preserve this docstring."""', large[0].text)
        self.assertEqual({chunk.signature for chunk in large}, {"def café(value: int) -> int"})
        self.assertIn("    )\r\n", large[1].text)
        self.assertEqual(
            [chunk.qualified_name for chunk in valid.symbol_chunks], ["café", "café", "café", "café.inner", "tiny"],
        )

    def test_chunk_bytes_and_hashes_match_original_crlf_unicode_source(self):
        result = self.chunk()
        self.assertEqual(result, self.chunk())
        for file in result:
            data = self.snapshot.read_text(file.path).encode("utf-8")
            self.assertEqual(file.sha256, hashlib.sha256(data).hexdigest())
            for chunk in (*file.line_chunks, *file.symbol_chunks):
                with self.subTest(path=file.path, start=chunk.start_byte):
                    piece = data[chunk.start_byte:chunk.end_byte]
                    self.assertEqual(piece, chunk.text.encode("utf-8"))
                    self.assertEqual(chunk.text_sha256, hashlib.sha256(piece).hexdigest())
                    self.assertEqual((chunk.repo_id, chunk.commit, chunk.path), ("fixture", self.commit, file.path))
        self.assertNotEqual(result[1].line_chunks[0].chunk_id, self.chunk(repo_id="other")[1].line_chunks[0].chunk_id)

    def test_oversized_statement_and_docstring_split_without_losing_source(self):
        _, normal = self.chunk()
        _, tight = self.chunk(max_lines=2, overlap=0)
        chunks = [chunk for chunk in tight.symbol_chunks if chunk.qualified_name == "café"]
        self.assertTrue(all(chunk.end_line - chunk.start_line < 2 for chunk in chunks))
        all_text = "".join(chunk.text for chunk in normal.symbol_chunks if chunk.qualified_name == "café")
        self.assertEqual("".join(chunk.text for chunk in chunks), all_text)
        self.assertTrue(all(left.end_byte == right.start_byte for left, right in zip(chunks, chunks[1:])))

    def test_syntax_error_uses_marked_line_fallback(self):
        broken, _ = self.chunk()
        self.assertEqual(broken.path, BROKEN)
        self.assertEqual(broken.diagnostic.line, 1)
        self.assertEqual(broken.symbol_chunks, tuple(replace(chunk, kind="fallback") for chunk in broken.line_chunks))
        self.assertTrue(all(chunk.qualified_name is None for chunk in broken.symbol_chunks))

    def test_rejects_invalid_budget_and_mismatched_pin(self):
        with self.assertRaisesRegex(ValueError, "line limit"):
            self.chunk(max_lines=1, overlap=1)
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            chunk_python_snapshot("fixture", self.snapshot, replace(self.inventory, commit="0" * 40))
