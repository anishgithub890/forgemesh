import hashlib
import unittest
from dataclasses import replace

from forgemesh.bm25 import LexicalMatch
from forgemesh.code_chunking import CodeChunk
from forgemesh.rank_fusion import ChannelRank, reciprocal_rank_fusion
from forgemesh.vector_index import DenseMatch, IndexScope, IndexScopeError


class TestRankFusion(unittest.TestCase):
    scope = IndexScope("fixture", "a" * 40, 1)

    def chunk(self, key):
        text = f"def {key}(): pass"
        data = text.encode()
        return CodeChunk(
            key, self.scope.repo_id, self.scope.commit, f"src/{key}.py", 0, len(data), 1, 1,
            hashlib.sha256(data).hexdigest(), text, "symbol", key,
        )

    def test_fuses_all_three_channels_using_only_rank_positions(self):
        a, b, c = (self.chunk(key) for key in ("a", "b", "c"))
        hits = reciprocal_rank_fusion(
            scope=self.scope, dense=[DenseMatch(b, 0.99), DenseMatch(a, 0.04)],
            bm25=[LexicalMatch(a, 120.0), LexicalMatch(c, 60.0)], symbols=[a],
        )
        self.assertEqual([hit.chunk for hit in hits], [a, b, c])
        self.assertEqual(hits[0].ranks, (ChannelRank("dense", 2), ChannelRank("bm25", 1), ChannelRank("symbol", 1)))
        self.assertAlmostEqual(hits[0].score, 1 / 62 + 2 / 61)
        self.assertAlmostEqual(hits[1].score, 1 / 61)
        self.assertAlmostEqual(hits[2].score, 1 / 62)

    def test_duplicates_keep_first_rank_and_do_not_add_extra_votes(self):
        a, b = self.chunk("a"), self.chunk("b")
        a_line = replace(a, kind="line", qualified_name=None)
        hits = reciprocal_rank_fusion(
            scope=self.scope, dense=[DenseMatch(a, 0.8), DenseMatch(a_line, 0.6), DenseMatch(b, 0.4)],
            bm25=[LexicalMatch(a_line, 5.0)], symbols=[a, a],
        )
        self.assertEqual([hit.chunk for hit in hits], [a, b])
        self.assertEqual(hits[0].ranks, (ChannelRank("dense", 1), ChannelRank("bm25", 1), ChannelRank("symbol", 1)))
        self.assertEqual(hits[1].ranks, (ChannelRank("dense", 3),))
        self.assertAlmostEqual(hits[0].score, 3 / 61)

    def test_ties_break_by_chunk_id_and_limit_is_enforced(self):
        a, b = self.chunk("a"), self.chunk("b")
        ranks = {"dense": [DenseMatch(b, 0.8)], "symbols": [a]}
        both = reciprocal_rank_fusion(scope=self.scope, **ranks)
        self.assertEqual(both[0].score, both[1].score)
        self.assertEqual([hit.chunk for hit in both], [a, b])
        self.assertEqual(reciprocal_rank_fusion(scope=self.scope, limit=1, **ranks), both[:1])
        self.assertEqual(reciprocal_rank_fusion(scope=self.scope), ())

    def test_rejects_out_of_scope_chunks_and_conflicting_provenance(self):
        a = self.chunk("a")
        for invalid in (replace(a, repo_id="other"), replace(a, commit="b" * 40)):
            with self.subTest(invalid=invalid), self.assertRaises(IndexScopeError):
                reciprocal_rank_fusion(scope=self.scope, symbols=[a, invalid], limit=1)
        for invalid in (replace(a, path="different.py"), replace(a, text_sha256="0" * 64)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Conflicting source"):
                reciprocal_rank_fusion(scope=self.scope, dense=[DenseMatch(a, 1)], symbols=[invalid])

    def test_invalid_rank_constant_and_limit_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "rank constant"):
            reciprocal_rank_fusion(scope=self.scope, k=-1)
        with self.assertRaisesRegex(ValueError, "limit"):
            reciprocal_rank_fusion(scope=self.scope, limit=0)
