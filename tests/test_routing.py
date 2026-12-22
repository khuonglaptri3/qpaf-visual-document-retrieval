"""Unit tests for qpaf.routing (Report §3.6, §3.7.3)."""
import unittest

import numpy as np

from qpaf.routing import (
    ROUTER_FEATURES,
    RidgeGainRouter,
    calibrate_margin_threshold,
    extract_router_features,
    random_control_replay,
    replay_budget_curve,
    score_margin,
)


class TestRouting(unittest.TestCase):
    def test_score_margin_normal_and_single_candidate(self):
        self.assertAlmostEqual(score_margin([0.2, 0.85, 0.65]), 0.20, places=12)
        # Review Focus: < 2 candidates returns 0.0
        self.assertEqual(score_margin([0.9]), 0.0)
        self.assertEqual(score_margin([]), 0.0)

    def test_calibrate_margin_threshold_minimum_feasible_and_fallback_all(self):
        # 4 queries with margins 0.05, 0.15, 0.25, 0.40
        # Only q1 (margin 0.05) benefits from Qwen4B; q2-q4 already match full quality without Qwen4B.
        margins = {"q1": 0.05, "q2": 0.15, "q3": 0.25, "q4": 0.40}
        full_ndcg = {"q1": 1.0, "q2": 1.0, "q3": 1.0, "q4": 1.0}
        base_ndcg = {"q1": 0.5, "q2": 1.0, "q3": 1.0, "q4": 1.0}
        full_hit1 = {"q1": 1.0, "q2": 1.0, "q3": 1.0, "q4": 1.0}
        base_hit1 = {"q1": 0.0, "q2": 1.0, "q3": 1.0, "q4": 1.0}

        cal = calibrate_margin_threshold(margins, full_ndcg, base_ndcg, full_hit1, base_hit1)
        self.assertEqual(cal["calls"], 1)
        self.assertGreater(cal["threshold"], 0.05)
        self.assertLess(cal["threshold"], 0.15)
        self.assertAlmostEqual(cal["mean_ndcg"], 1.0, places=12)

        # Fallback: every query needs Qwen4B to stay within tolerance -> selects all 4 calls
        base_low = {"q1": 0.0, "q2": 0.0, "q3": 0.0, "q4": 0.0}
        cal_all = calibrate_margin_threshold(margins, full_ndcg, base_low, full_hit1, base_low)
        self.assertEqual(cal_all["calls"], 4)

    def test_replay_budget_curve_and_domain_random_control(self):
        # Tied margins (q_b and q_a both 0.1) break ties by ascending query_id -> q_a selected first
        margins = {"q_b": 0.1, "q_a": 0.1, "q_c": 0.5, "q_d": 0.8}
        full = {"q_a": 1.0, "q_b": 0.8, "q_c": 0.9, "q_d": 0.7}
        base = {"q_a": 0.2, "q_b": 0.4, "q_c": 0.5, "q_d": 0.7}

        curve = replay_budget_curve(margins, full, base)
        self.assertEqual(len(curve), 5)  # budgets 0..4
        self.assertAlmostEqual(curve[0]["mean_metric"], np.mean(list(base.values())), places=12)
        self.assertAlmostEqual(curve[4]["mean_metric"], np.mean(list(full.values())), places=12)
        # Budget 1 picks q_a (gain +0.8 over 4 queries = +0.20)
        self.assertAlmostEqual(curve[1]["mean_metric"] - curve[0]["mean_metric"], 0.20, places=12)

        # Domain-stratified random control matches quotas across domains
        domains = {"q_a": "physics", "q_b": "physics", "q_c": "energy", "q_d": "energy"}
        rand = random_control_replay(full, base, budget=2, draws=200, seed=20261209, domains=domains)
        self.assertEqual(rand["budget"], 2)
        self.assertGreater(rand["mean_metric"], curve[0]["mean_metric"])
        self.assertLess(rand["mean_metric"], curve[4]["mean_metric"])

    def test_extract_router_features_with_and_without_fusion(self):
        self.assertEqual(len(ROUTER_FEATURES), 8)
        f_with = extract_router_features(
            "What is annual revenue?",
            ["annual revenue $14B", "", "membership 1.8M"],
            bge_scores=[0.9, 0.4, 0.1],
            fusion_scores=[0.2, 0.8, 0.5],
        )
        self.assertEqual(f_with.shape, (8,))
        self.assertAlmostEqual(float(f_with[0]), 4.0)  # query words
        self.assertAlmostEqual(float(f_with[1]), 3.0)  # candidate count
        self.assertAlmostEqual(float(f_with[2]), 0.5)  # bge top margin 0.9 - 0.4
        self.assertAlmostEqual(float(f_with[3]), 1.0)  # fusion present
        self.assertAlmostEqual(float(f_with[4]), 0.3)  # fusion top margin 0.8 - 0.5
        self.assertAlmostEqual(float(f_with[5]), 1.0)  # disagreement (top 0 != top 1)
        self.assertAlmostEqual(float(f_with[7]), 1.0 / 3.0, places=12)  # empty OCR fraction

        # Review Focus: unavailable initial fusion scores -> present=0, fusion_margin=0, disagreement=0
        f_none = extract_router_features(
            "What is annual revenue?",
            ["annual revenue $14B", ""],
            bge_scores=[0.9, 0.4],
            fusion_scores=None,
        )
        self.assertEqual(float(f_none[3]), 0.0)
        self.assertEqual(float(f_none[4]), 0.0)
        self.assertEqual(float(f_none[5]), 0.0)

    def test_ridge_gain_router_fit_and_eta_decision(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 8))
        true_beta = np.array([0.05, -0.02, -0.15, 0.0, 0.0, 0.10, 0.01, 0.03])
        y = 0.04 + X @ true_beta

        router = RidgeGainRouter(alpha=1e-4).fit(X, y, mean_qwen_ms=2000.0)
        preds = router.predict_gain(X)
        np.testing.assert_allclose(preds, y, atol=1e-3)

        # Strict inequality Δ(q) - η · t_Qwen > 0 (retains BGE on equality)
        decisions_zero = router.should_call_qwen(X, eta=0.0)
        np.testing.assert_array_equal(decisions_zero, preds > 0.0)
        # Huge penalty calls nobody
        decisions_high = router.should_call_qwen(X, eta=1.0)
        self.assertFalse(decisions_high.any())

    def test_calibrate_margin_threshold_rejects_nan_and_negative_tolerance(self):
        m = {"q1": 0.1, "q2": 0.2}
        u = {"q1": 1.0, "q2": 1.0}
        with self.assertRaises(ValueError):
            calibrate_margin_threshold({"q1": float("nan"), "q2": 0.2}, u, u, u, u)
        with self.assertRaises(ValueError):
            calibrate_margin_threshold(m, u, u, u, u, tol_ndcg=-0.005)
        with self.assertRaises(ValueError):
            calibrate_margin_threshold(m, u, u, u, u, tol_hit1=-0.01)


if __name__ == "__main__":
    unittest.main()
