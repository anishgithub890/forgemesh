import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from examples.day025_dependency_graph import FILES, WORKER, create_graph_fixture
from examples.day055_research_agent import HallucinatedRetriever, QUERY, TASK
from forgemesh.application.workflow.research import research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.context_packing import pack_context
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.vector_index import IndexScope, IndexScopeError


class TestResearchAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        cls.scope = IndexScope("research-test", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths=FILES))
        files = chunk_python_snapshot(cls.scope.repo_id, cls.snapshot, inventory)
        cls.index = BM25Index(cls.scope, (chunk for file in files for chunk in file.symbol_chunks))

    def test_research_returns_exact_citations_that_pack_into_context(self):
        (evidence,) = research(self.scope, self.snapshot, self.index, query=QUERY)
        citation = evidence.citation
        self.assertEqual(citation.path, WORKER)
        self.assertEqual(citation.commit, self.scope.commit)
        self.assertEqual((citation.start_line, citation.end_line), (4, 5))
        data = self.snapshot.read_text(WORKER).encode("utf-8")
        source = data[citation.start_byte:citation.end_byte]
        self.assertEqual(citation.text_sha256, hashlib.sha256(source).hexdigest())
        packed = pack_context(
            self.scope, self.snapshot, [evidence.candidate], task=TASK, window=1024, output_tokens=128,
        )
        self.assertEqual(packed.status, "packed")
        self.assertEqual(packed.evidence[0].citation, citation)
        self.assertEqual(json.loads(packed.prompt.splitlines()[-1])["text"].encode("utf-8"), source)

    def test_hallucinated_line_range_is_rejected_at_research_boundary(self):
        with self.assertRaisesRegex(SnapshotError, "source bytes and lines"):
            research(self.scope, self.snapshot, HallucinatedRetriever(self.index), query=QUERY)

    def test_rejects_entire_batch_when_a_citation_is_forged(self):
        (match,) = self.index.search(QUERY, scope=self.scope)
        for changes in (
            {"chunk_id": "invented"}, {"text_sha256": "0" * 64}, {"path": "src/ghost.py"},
            {"repo_id": "another-repo"}, {"commit": "0" * 40},
        ):
            fake = replace(match, chunk=replace(match.chunk, **changes))
            retriever = Mock()
            retriever.search.return_value = (match, fake)
            with self.subTest(changes=changes), self.assertRaises(SnapshotError):
                research(self.scope, self.snapshot, retriever, query=QUERY)

    def test_research_rejects_wrong_snapshot_before_search_and_wrong_generation_at_index(self):
        retriever = Mock()
        with self.assertRaisesRegex(SnapshotError, "same commit"):
            research(replace(self.scope, commit="0" * 40), self.snapshot, retriever, query=QUERY)
        retriever.search.assert_not_called()
        with self.assertRaises(IndexScopeError):
            research(replace(self.scope, generation=2), self.snapshot, self.index, query=QUERY)

    def test_no_match_returns_empty_evidence(self):
        self.assertEqual(research(self.scope, self.snapshot, self.index, query="missingidentifier"), ())
