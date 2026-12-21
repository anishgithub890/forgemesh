import hashlib
import unittest
from dataclasses import replace
from unittest.mock import patch

from forgemesh.code_chunking import CodeChunk
from forgemesh.inference.embeddings import Embedding, cosine_similarity
from forgemesh.vector_index import EmbeddingSpace, IndexedChunk, IndexScope, IndexScopeError, InMemoryVectorIndex


def make_entry(scope, name, values):
    text = f"def {name}(): pass"
    data = text.encode()
    digest = hashlib.sha256(data).hexdigest()
    chunk = CodeChunk(
        name, scope.repo_id, scope.commit, f"src/{name}.py", 0, len(data), 1, 1, digest,
        text, "symbol", name,
    )
    return IndexedChunk(chunk, Embedding("fixture", "revision-1", values))


class TestVectorIndex(unittest.TestCase):
    def setUp(self):
        self.index = InMemoryVectorIndex()
        self.scope = IndexScope("repo", "a" * 40, 1)
        self.space = EmbeddingSpace("fixture", "revision-1", 2)
        self.query = Embedding("fixture", "revision-1", (1, 0))
        self.a = make_entry(self.scope, "a", (3, 4))
        self.b = make_entry(self.scope, "b", (3, 4))
        self.c = make_entry(self.scope, "c", (1, 0))

    def test_exact_search_limits_and_breaks_ties_by_chunk_id(self):
        self.index.publish(self.scope, self.space, [self.b, self.a, self.c])
        matches = self.index.search(self.query, scope=self.scope, limit=2)
        self.assertEqual([match.chunk for match in matches], [self.c.chunk, self.a.chunk])
        self.assertEqual([match.score for match in matches], [1.0, 0.6])

    def test_repository_and_commit_are_filtered_before_scoring(self):
        self.index.publish(self.scope, self.space, [self.a])
        for scope in (replace(self.scope, repo_id="other"), replace(self.scope, commit="b" * 40)):
            self.index.publish(scope, self.space, [make_entry(scope, "decoy", (1, 0))])
        with patch("forgemesh.vector_index.cosine_similarity", wraps=cosine_similarity) as score:
            matches = self.index.search(self.query, scope=self.scope, limit=10)
        score.assert_called_once_with(self.query, self.a.embedding)
        self.assertEqual([match.chunk for match in matches], [self.a.chunk])

    def test_unknown_scope_and_incompatible_queries_are_denied(self):
        self.index.publish(self.scope, self.space, [self.a])
        with patch("forgemesh.vector_index.cosine_similarity") as score:
            for scope in (replace(self.scope, repo_id="unknown"), replace(self.scope, commit="b" * 40)):
                with self.subTest(scope=scope), self.assertRaises(IndexScopeError):
                    self.index.search(self.query, scope=scope)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                self.index.search(replace(self.query, values=(1,)), scope=self.scope)
            with self.assertRaisesRegex(ValueError, "revision"):
                self.index.search(replace(self.query, model_revision="revision-2"), scope=self.scope)
            with self.assertRaisesRegex(ValueError, "limit"):
                self.index.search(self.query, scope=self.scope, limit=0)
            score.assert_not_called()

    def test_publish_replaces_generation_and_rejects_stale_requests(self):
        self.index.publish(self.scope, self.space, [self.a])
        next_scope = replace(self.scope, generation=2)
        self.index.publish(next_scope, self.space, [self.c])
        with self.assertRaises(IndexScopeError):
            self.index.search(self.query, scope=self.scope)
        with self.assertRaises(IndexScopeError):
            self.index.publish(self.scope, self.space, [self.a])
        self.assertEqual([match.chunk for match in self.index.search(self.query, scope=next_scope)], [self.c.chunk])

    def test_failed_publish_keeps_previous_generation_active(self):
        self.index.publish(self.scope, self.space, [self.a])
        next_scope = replace(self.scope, generation=2)
        invalid = (
            (make_entry(replace(self.scope, repo_id="other"), "other", (1, 0)), IndexScopeError),
            (make_entry(replace(self.scope, commit="b" * 40), "other", (1, 0)), IndexScopeError),
            (make_entry(self.scope, "wrong_dimensions", (1,)), ValueError),
            (self.c, ValueError),
        )
        for entry, error in invalid:
            with self.subTest(entry=entry), self.assertRaises(error):
                self.index.publish(next_scope, self.space, [self.c, entry])
            self.assertEqual([match.chunk for match in self.index.search(self.query, scope=self.scope)], [self.a.chunk])
        with self.assertRaises(IndexScopeError):
            self.index.search(self.query, scope=next_scope)

    def test_slower_publish_cannot_overwrite_a_newer_generation(self):
        next_scope = replace(self.scope, generation=2)
        newer_scope = replace(self.scope, generation=3)

        def stage_slowly():
            yield self.a
            self.index.publish(newer_scope, self.space, [self.c])

        with self.assertRaises(IndexScopeError):
            self.index.publish(next_scope, self.space, stage_slowly())
        self.assertEqual([match.chunk for match in self.index.search(self.query, scope=newer_scope)], [self.c.chunk])

    def test_empty_generation_exists_and_returns_no_matches(self):
        self.index.publish(self.scope, self.space, [])
        self.assertEqual(self.index.search(self.query, scope=self.scope), ())
