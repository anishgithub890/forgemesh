import asyncio
import hashlib
import json
import unittest
from unittest.mock import AsyncMock

import httpx

from forgemesh.code_chunking import CodeChunk
from forgemesh.inference.errors import InferenceTimeoutError, InvalidInferenceResponseError
from forgemesh.inference.reranker import LlamaCppReranker, RERANKER_MODEL
from forgemesh.rank_fusion import ChannelRank, FusedMatch
from forgemesh.reranking import rerank_fused


def make_match(i):
    text = f"def example_{i}(): pass"
    data = text.encode()
    chunk = CodeChunk(
        str(i), "fixture", "a" * 40, "src/fixture.py", 0, len(data), i, i,
        hashlib.sha256(data).hexdigest(), text, "symbol", f"example_{i}",
    )
    return FusedMatch(chunk, 1 / (60 + i), (ChannelRank("dense", i),))


class TestReranking(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fused = tuple(make_match(i) for i in range(1, 23))

    async def test_reranks_twenty_returns_five_and_preserves_evidence(self):
        scorer = AsyncMock()
        scorer.score.return_value = list(range(20))
        result = await rerank_fused("query", self.fused, scorer)
        scorer.score.assert_awaited_once_with("query", tuple(match.chunk.text for match in self.fused[:20]))
        self.assertEqual(result.considered, 20)
        self.assertIsNone(result.fallback_reason)
        self.assertEqual([match.fused_rank for match in result.matches], [20, 19, 18, 17, 16])
        self.assertEqual([match.rerank_score for match in result.matches], [19, 18, 17, 16, 15])
        self.assertIs(result.matches[0].fused, self.fused[19])

    async def test_deadline_cancels_scoring_and_falls_back_to_the_original_five(self):
        cancelled = asyncio.Event()

        async def wait_for_backend(*args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        scorer = AsyncMock()
        scorer.score.side_effect = wait_for_backend
        result = await rerank_fused("query", self.fused, scorer, timeout_seconds=0.01)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(result.fallback_reason, "timeout")
        self.assertEqual([match.fused for match in result.matches], list(self.fused[:5]))
        self.assertTrue(all(match.rerank_score is None for match in result.matches))

    async def test_backend_timeout_and_ties_keep_fused_order(self):
        scorer = AsyncMock()
        scorer.score.side_effect = InferenceTimeoutError("socket timed out")
        self.assertEqual((await rerank_fused("query", self.fused, scorer)).fallback_reason, "timeout")
        scorer.score.side_effect = None
        scorer.score.return_value = [0.5] * 20
        result = await rerank_fused("query", self.fused, scorer)
        self.assertIsNone(result.fallback_reason)
        self.assertEqual([match.fused for match in result.matches], list(self.fused[:5]))

    async def test_invalid_scores_fail_and_empty_candidates_skip_backend(self):
        scorer = AsyncMock()
        empty = await rerank_fused("query", (), scorer)
        self.assertEqual(empty.matches, ())
        self.assertEqual(empty.considered, 0)
        scorer.score.assert_not_called()
        for values in ([1], [0.1, float("nan")], [0.1, True]):
            scorer.score.return_value = values
            with self.subTest(values=values), self.assertRaises(InvalidInferenceResponseError):
                await rerank_fused("query", self.fused[:2], scorer)


class TestLlamaCppReranker(unittest.IsolatedAsyncioTestCase):
    async def test_sends_full_batch_to_loopback_and_restores_input_order(self):
        def handle(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:9931/v1/rerank")
            self.assertEqual(request.method, "POST")
            self.assertEqual(json.loads(request.content), {
                "model": RERANKER_MODEL, "query": "query", "documents": ["one", "two"], "top_n": 2,
            })
            return httpx.Response(200, json={
                "model": RERANKER_MODEL,
                "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}],
            })

        scorer = LlamaCppReranker(transport=httpx.MockTransport(handle))
        self.assertEqual(await scorer.score("query", ["one", "two"]), (0.2, 0.9))

    async def test_rejects_missing_duplicate_and_out_of_range_indices(self):
        for indices in ((0,), (0, 0), (0, 2), (0, True)):
            response = httpx.Response(200, json={
                "model": RERANKER_MODEL,
                "results": [{"index": index, "relevance_score": 0.2} for index in indices],
            })
            scorer = LlamaCppReranker(transport=httpx.MockTransport(lambda request: response))
            with self.subTest(indices=indices), self.assertRaises(InvalidInferenceResponseError):
                await scorer.score("query", ["one", "two"])
