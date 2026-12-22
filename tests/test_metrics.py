"""Unit tests for qpaf.metrics (Report §2.7 Table 2.1, §3.8)."""
import math
import unittest

from qpaf.metrics import (
    L4_USD_PER_SECOND,
    candidate_coverage,
    check_non_inferiority,
    estimate_gpu_cost_per_1k,
    evaluate_rankings,
    paired_bootstrap_ci,
    query_metrics,
    rank_items,
    replay_latency_summary,
)


class TestMetrics(unittest.TestCase):
    def test_query_metrics_binary_graded_and_zero_coverage(self):
        # First relevant result at rank 3 -> RR@10 = 1/3 (§3.8.1 worked example)
        m = query_metrics([0, 0, 1, 0], relevant_total_gains=1, ks=(1, 3, 10))
        self.assertAlmostEqual(m["mrr_at_10"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m["ndcg_at_10"], (1.0 / math.log2(4)) / 1.0, places=12)
        self.assertEqual(m["hit_at_1"], 0.0)
        self.assertEqual(m["hit_at_3"], 1.0)
        self.assertEqual(m["recall_at_3"], 1.0)

        # Multiple relevant items: Hit@1 == 1.0 while Recall@1 == 0.5 (§3.8.1)
        m_multi = query_metrics([1, 0, 1], relevant_total_gains=2, ks=(1, 3, 10))
        self.assertEqual(m_multi["hit_at_1"], 1.0)
        self.assertAlmostEqual(m_multi["recall_at_1"], 0.5, places=12)
        self.assertAlmostEqual(m_multi["recall_at_3"], 1.0, places=12)

        # Graded relevance (linear gains [2, 1] -> ideal DCG = 2/log2(2) + 1/log2(3))
        m_graded = query_metrics([1, 2], relevant_total_gains=[2, 1], graded=True)
        expected_dcg = 1.0 / math.log2(2) + 2.0 / math.log2(3)
        expected_idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
        self.assertAlmostEqual(m_graded["ndcg_at_10"], expected_dcg / expected_idcg, places=12)

        # Review Focus: query with known relevant item but zero relevant candidates scores 0.0 and stays in average
        agg, per_q = evaluate_rankings(
            {"q1": ["p1", "p2"], "q2": ["p9"]},
            {"q1": {"p1": 1}, "q2": {"p_missing": 1}},
        )
        self.assertEqual(per_q["q2"]["ndcg_at_10"], 0.0)
        self.assertAlmostEqual(agg["ndcg_at_10"], 0.5, places=12)
        self.assertEqual(rank_items(["b", "a"], [1.0, 1.0]), [1, 0])

    def test_candidate_coverage(self):
        cov = candidate_coverage(
            {"q1": ["p1", "p2"], "q2": ["p3"], "q3": ["p4"]},
            {"q1": {"p2": 1}, "q2": {"p9": 1}, "q3": {"p4": 1}},
        )
        self.assertAlmostEqual(cov, 2.0 / 3.0, places=12)

    def test_paired_bootstrap_query_cluster_and_single_cluster_stratum(self):
        a = {"q1": 0.9, "q2": 0.8, "q3": 0.7, "q4": 0.6}
        b = {"q1": 0.8, "q2": 0.8, "q3": 0.5, "q4": 0.7}
        rep1 = paired_bootstrap_ci(a, b, resamples=500, seed=20260820)
        rep2 = paired_bootstrap_ci(a, b, resamples=500, seed=20260820)
        self.assertAlmostEqual(rep1["mean_delta"], 0.05, places=12)
        self.assertEqual(rep1["ci95"], rep2["ci95"])  # deterministic seed
        self.assertEqual(rep1["wtl"], {"wins": 2, "ties": 1, "losses": 1})

        # Review Focus: stratified cluster bootstrap with a single-cluster stratum (as Finance/Economics in §4.3.2)
        clusters = {"q1": "c1", "q2": "c2", "q3": "c3", "q4": "c3"}
        strata = {"q1": "finance", "q2": "esg", "q3": "esg", "q4": "esg"}
        rep_strat = paired_bootstrap_ci(a, b, clusters=clusters, strata=strata, resamples=500, seed=20260820)
        self.assertAlmostEqual(rep_strat["mean_delta"], 0.05, places=12)
        self.assertLessEqual(rep_strat["ci95"][0], rep_strat["ci95"][1])

    def test_non_inferiority_and_cost_latency(self):
        self.assertTrue(check_non_inferiority([-0.004, 0.002], tolerance=0.005))
        self.assertFalse(check_non_inferiority([-0.006, 0.002], tolerance=0.005))

        # §3.8.3 worked cost example: 200 ms at USD 0.0002/s -> USD 0.04 per 1,000 queries
        self.assertAlmostEqual(estimate_gpu_cost_per_1k(200.0, rate_usd_per_s=0.0002), 0.04, places=12)
        self.assertAlmostEqual(estimate_gpu_cost_per_1k(153.65, rate_usd_per_s=L4_USD_PER_SECOND), 0.0316519, places=6)

        # Replay latency summary t_replay = t_base + I_qwen * t_qwen
        lat = replay_latency_summary(
            {"q1": 100.0, "q2": 200.0, "q3": 150.0},
            {"q1": 2000.0, "q2": 1000.0, "q3": 3000.0},
            {"q1": True, "q2": False, "q3": False},
        )
        # Replayed values: [2100, 200, 150] -> mean=816.6667, p50=200
        self.assertAlmostEqual(lat["mean_ms"], (2100.0 + 200.0 + 150.0) / 3.0, places=12)
        self.assertAlmostEqual(lat["p50_ms"], 200.0, places=12)

        # Review Focus: negative or non-finite latency raises ValueError
        with self.assertRaises(ValueError):
            replay_latency_summary({"q1": -1.0}, {"q1": 10.0}, {"q1": True})
        with self.assertRaises(ValueError):
            estimate_gpu_cost_per_1k(float("nan"))

    def test_query_metrics_binary_mode_uses_binary_idcg_and_rejects_bool(self):
        # Perfect ranking of grades [2, 1] under graded=False must yield nDCG@10 = 1.0
        m = query_metrics([2, 1], relevant_total_gains=[2, 1], graded=False)
        self.assertAlmostEqual(m["ndcg_at_10"], 1.0, places=12)
        with self.assertRaises(ValueError):
            query_metrics([1, 0], relevant_total_gains=True)

    def test_paired_bootstrap_ci_respects_strata_without_clusters(self):
        a = {"q1": 0.9, "q2": 0.8, "q3": 0.7}
        b = {"q1": 0.7, "q2": 0.8, "q3": 0.6}
        strata = {"q1": "s1", "q2": "s2", "q3": "s2"}
        rep = paired_bootstrap_ci(a, b, strata=strata, resamples=200, seed=20260820)
        self.assertEqual(rep["bootstrap"]["unit"], "stratified_query")
        self.assertAlmostEqual(rep["mean_delta"], (0.2 + 0.0 + 0.1) / 3.0, places=12)


if __name__ == "__main__":
    unittest.main()
