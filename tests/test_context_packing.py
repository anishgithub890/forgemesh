import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day025_dependency_graph import UTILITY, WORKER
from examples.day033_context_packing import GIANT, PATHS, SCHEMA, TASK, create_packing_fixture
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.context_packing import EvidenceCandidate, pack_context
from forgemesh.inference.token_budget import estimate_prompt_tokens, estimate_text_tokens
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope


class TestContextPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_packing_fixture(repo)
        cls.scope = IndexScope("fixture", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=PATHS)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths=PATHS))
        files = chunk_python_snapshot("fixture", cls.snapshot, inventory)
        cls.files = {file.path: file for file in files}

    def pack(self, candidates, *, window=1600):
        return pack_context(
            self.scope, self.snapshot, candidates, task=TASK, window=window, output_tokens=192,
            response_schema=SCHEMA, margin_tokens=32,
        )

    def test_exact_boundary_counts_prompt_output_schema_and_margin(self):
        chunk, = self.files[WORKER].symbol_chunks
        candidates = [EvidenceCandidate(chunk, 1)]
        broad = self.pack(candidates)
        allowed = broad.budget
        window = (estimate_prompt_tokens(broad.prompt) + allowed.output_tokens
                  + estimate_text_tokens(json.dumps(SCHEMA)) + allowed.margin_tokens)
        packed = self.pack(candidates, window=window)
        self.assertEqual(packed.status, "packed")
        self.assertEqual(packed.budget.remaining_tokens, 0)
        self.assertEqual(packed.budget.schema_tokens, estimate_text_tokens(json.dumps(SCHEMA)))
        self.assertEqual(estimate_prompt_tokens(packed.prompt),
                         packed.budget.base_prompt_tokens + packed.budget.evidence_tokens)
        record = json.loads(packed.prompt.splitlines()[-1])
        data = self.snapshot.read_text(record["path"]).encode()
        exact = data[record["start_byte"]:record["end_byte"]]
        self.assertEqual(record["text"].encode(), exact)
        self.assertEqual(record["text_sha256"], hashlib.sha256(exact).hexdigest())
        self.assertEqual((record["start_line"], record["end_line"]), (chunk.start_line, chunk.end_line))
        self.assertEqual(self.pack(candidates, window=window - 1).reason, "no_evidence_fits")

    def test_greedy_density_skips_overlapping_and_oversized_evidence(self):
        worker = self.files[WORKER]
        chunk, = worker.symbol_chunks
        overlapping, = worker.line_chunks
        utility, = self.files[UTILITY].symbol_chunks
        giant, = self.files[GIANT].symbol_chunks
        candidates = [
            EvidenceCandidate(overlapping, 1), EvidenceCandidate(giant, 100), EvidenceCandidate(chunk, 1),
            EvidenceCandidate(utility, 0.4), EvidenceCandidate(chunk, 1),
        ]
        packed = self.pack(candidates)
        self.assertEqual(packed, self.pack(reversed(candidates)))
        self.assertEqual([item.citation.chunk_id for item in packed.evidence], [chunk.chunk_id, utility.chunk_id])
        self.assertEqual((packed.skipped_budget, packed.skipped_overlap), (1, 2))

    def test_tiny_budget_and_giant_chunk_report_insufficient_context(self):
        giant, = self.files[GIANT].symbol_chunks
        candidates = [EvidenceCandidate(giant, 1)]
        for window, reason in ((136, "fixed_budget"), (1600, "no_evidence_fits")):
            with self.subTest(window=window):
                packed = self.pack(candidates, window=window)
                self.assertEqual((packed.status, packed.reason), ("insufficient_context", reason))
                self.assertIsNone(packed.prompt)
                self.assertEqual(packed.evidence, ())
        self.assertEqual(self.pack([]).reason, "no_evidence")

    def test_rejects_wrong_revision_tampered_text_and_wrong_lines(self):
        chunk, = self.files[WORKER].symbol_chunks
        for invalid in (
            replace(chunk, repo_id="other"), replace(chunk, commit="f" * 40),
            replace(chunk, text="forged"), replace(chunk, start_line=1),
            replace(chunk, end_byte=chunk.end_byte + 1), replace(chunk, text_sha256="0" * 64),
        ):
            with self.subTest(chunk=invalid), self.assertRaises(SnapshotError):
                self.pack([EvidenceCandidate(invalid, 0.01)])
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            pack_context(replace(self.scope, commit="f" * 40), self.snapshot, [],
                         task=TASK, window=1600, output_tokens=192)
