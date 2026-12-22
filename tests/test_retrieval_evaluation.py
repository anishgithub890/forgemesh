import json
import subprocess
import sys
import unittest
from dataclasses import replace

from forgemesh.retrieval_evaluation import QueryMeasurement, improves_quality, score_ranking, summarize


class TestRetrievalEvaluation(unittest.TestCase):
    def test_duplicate_hits_count_once_and_missing_relevance_stays_in_denominator(self):
        scores = score_ranking(("miss", "a", "a", "x", "y", "z", "b"), frozenset({"a", "b", "c"}))
        self.assertEqual((scores.recall_at_5, scores.recall_at_10, scores.reciprocal_rank), (1 / 3, 2 / 3, 0.5))
        self.assertEqual(score_ranking((), frozenset({"a"})).reciprocal_rank, 0)
        with self.assertRaisesRegex(ValueError, "relevant"):
            score_ranking(("a",), frozenset())

    def test_summary_uses_paired_queries_and_nearest_rank_p95(self):
        metrics = score_ranking(("a",), frozenset({"a"}))
        report = summarize(QueryMeasurement(metrics, ms, 30) for ms in range(1, 21))
        self.assertEqual((report.queries, report.retrieval_p95_ms, report.mean_selected_tokens), (20, 19, 30))
        self.assertEqual((report.recall_at_5, report.recall_at_10, report.mrr), (1, 1, 1))

    def test_quality_gate_keeps_baseline_on_ties_and_regressions(self):
        base = summarize([QueryMeasurement(score_ranking(("miss", "a"), frozenset({"a"})), 1, 0)])
        self.assertFalse(improves_quality(base, [base]))
        self.assertFalse(improves_quality(replace(base, recall_at_5=0.8, mrr=0.9), [base]))
        self.assertTrue(improves_quality(replace(base, mrr=0.9), [base]))

    def test_noise_fixture_reports_irrelevant_dense_hit_and_remains_ineligible(self):
        raw = subprocess.check_output([sys.executable, "-m", "examples.day035_retrieval_evaluation", "--inject-noise"])
        report = json.loads(raw)
        self.assertEqual(report["gate"]["decision"], "defer")
        row = next(query for query in report["queries"] if query["query_id"] == "email")
        self.assertEqual(row["channel_top"]["dense"][0]["symbol"], "clamp_to_byte")
        self.assertEqual(row["channel_top"]["bm25"][0]["symbol"], "normalize_email")
        self.assertEqual(row["channel_top"]["rrf"][0]["symbol"], "normalize_email")
        for condition in row["conditions"].values():
            self.assertTrue(all(citation["commit"] == report["scope"]["commit"] for citation in condition["citations"]))
