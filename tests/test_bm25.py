import hashlib
import unittest
from dataclasses import replace
from math import log1p

import bm25s

from forgemesh.bm25 import B, K1, BM25Index, tokenize_code
from forgemesh.code_chunking import CodeChunk
from forgemesh.vector_index import IndexScope, IndexScopeError


class TestBM25(unittest.TestCase):
    scope = IndexScope("fixture", "a" * 40, 1)

    def chunk(self, key, text):
        data = text.encode("utf-8")
        return CodeChunk(
            key, self.scope.repo_id, self.scope.commit, f"src/{key}.py", 0, len(data), 1, 1,
            hashlib.sha256(data).hexdigest(), text, "line",
        )

    def test_tokenizer_keeps_whole_identifiers_and_unique_parts_per_occurrence(self):
        self.assertEqual(
            tokenize_code("readHTTPResponse café_cache readHTTPResponse foo_foo"),
            ("readhttpresponse", "read", "http", "response", "café_cache", "café", "cache",
             "readhttpresponse", "read", "http", "response", "foo_foo", "foo"),
        )

    def test_exact_identifier_ranks_above_split_matches_and_returns_source(self):
        exact = self.chunk("exact", "def readHTTPResponse(value): return value")
        partial = self.chunk("partial", "def read_http_response(value): return value")
        index = BM25Index(self.scope, [partial, exact])
        matches = index.search("readHTTPResponse", scope=self.scope)
        self.assertEqual([match.chunk for match in matches], [exact, partial])
        self.assertGreater(matches[0].score, matches[1].score)
        self.assertEqual(index.search("readHTTPResponse", scope=self.scope, limit=1), matches[:1])

    def test_document_frequency_and_length_normalization_match_bm25s(self):
        chunks = [
            self.chunk("repeat", "retry_request retry_request"),
            self.chunk("single", "retry_request padding"),
            self.chunk("long", "retry_request padding more words here"),
            self.chunk("miss", "different"),
        ]
        index = BM25Index(self.scope, chunks)
        query = "retry_request"
        matches = index.search(query, scope=self.scope)
        self.assertEqual([match.chunk.chunk_id for match in matches], ["repeat", "single", "long"])
        self.assertEqual(index.search(f"{query} {query}", scope=self.scope), matches)
        reference = bm25s.BM25(method="lucene", k1=K1, b=B)
        reference.index([list(tokenize_code(chunk.text)) for chunk in chunks], show_progress=False)
        scores = reference.get_scores(list(tokenize_code(query)))
        for match, score in zip(matches, scores[:3], strict=True):
            self.assertAlmostEqual(match.score, float(score), places=6)
        self.assertEqual(float(scores[3]), 0)
        expected = 3 * log1p(1.5 / 3.5) * 2 / (2 + K1 * (1 - B + B * 6 / 4.5))
        self.assertAlmostEqual(matches[0].score, expected)

    def test_empty_unknown_queries_and_empty_corpus(self):
        index = BM25Index(self.scope, [self.chunk("example", "pass")])
        for query in ("", "  !? ", "unseen"):
            self.assertEqual(index.search(query, scope=self.scope), ())
        for chunks in ([], [self.chunk("blank", "")]):
            self.assertEqual(BM25Index(self.scope, chunks).search("pass", scope=self.scope), ())

    def test_ties_and_scope_validation(self):
        a = self.chunk("a", "pass")
        b = self.chunk("b", "pass")
        index = BM25Index(self.scope, [b, a])
        self.assertEqual([match.chunk for match in index.search("pass", scope=self.scope)], [a, b])
        for scope in (replace(self.scope, repo_id="other"), replace(self.scope, commit="b" * 40),
                      replace(self.scope, generation=2)):
            with self.subTest(scope=scope), self.assertRaises(IndexScopeError):
                index.search("pass", scope=scope)
        with self.assertRaises(IndexScopeError):
            BM25Index(self.scope, [replace(a, repo_id="other")])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            BM25Index(self.scope, [a, a])
        with self.assertRaisesRegex(ValueError, "limit"):
            index.search("pass", scope=self.scope, limit=0)
