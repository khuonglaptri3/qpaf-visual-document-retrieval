"""Unit tests for qpaf.fusion (Report §3.3–§3.4, Table 3.2)."""
import math
import unittest

import numpy as np

from qpaf.features import build_features
from qpaf.fusion import (
    AnchoredFusionGate,
    FusionGate,
    FusionOutput,
    PairwiseLoss,
    combsum_scores,
    fit_static_weights,
    listwise_loss,
    loss_alignment_diagnostic,
    ndcg_weighted_pairwise_loss,
    pairwise_logistic_loss,
    rrf_scores,
    simplex_grid,
    static_scores,
)


class TestFusion(unittest.TestCase):
    def test_simplex_grid_and_static_combsum_rrf(self):
        grid = simplex_grid(10)
        self.assertEqual(len(grid), 66)
        for w in grid:
            self.assertAlmostEqual(sum(w), 1.0, places=12)
            self.assertTrue(all(x >= 0.0 for x in w))

        # Report §3.3.3 worked example: normalized scores (0.80, 0.60, 0.70) with (0.2, 0.3, 0.5) -> 0.69
        # Construct raw scores whose min-max includes [0.0, 0.8, 1.0], [0.0, 0.6, 1.0], [0.0, 0.7, 1.0]
        raw = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.8, 0.6, 0.7],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        s_static = static_scores(raw, (0.2, 0.3, 0.5))
        self.assertAlmostEqual(float(s_static[1]), 0.69, places=12)

        s_comb = combsum_scores(raw)
        self.assertAlmostEqual(float(s_comb[1]), (0.8 + 0.6 + 0.7) / 3.0, places=12)

        # RRF with k0=60 and tie-breaking by ascending page_id
        tie_raw = np.array([[5.0, 1.0, 1.0], [5.0, 2.0, 2.0]], dtype=np.float64)
        s_rrf = rrf_scores(tie_raw, ["p2", "p1"], k0=60)
        # p1 wins all 3 channels (rank 1 in bm25 via tie-break, rank 1 in dense & visual)
        self.assertAlmostEqual(float(s_rrf[1]), 3.0 / 61.0, places=12)
        self.assertAlmostEqual(float(s_rrf[0]), 3.0 / 62.0, places=12)

        # fit_static_weights recovers channel 2 when only channel 2 ranks the positive first
        queries = [
            {
                "query_id": "q1",
                "page_ids": ["p1", "p2"],
                "raw_scores": np.array([[10.0, 10.0, 0.0], [0.0, 0.0, 10.0]]),
                "labels": [0, 1],
                "relevant_total": 1,
            }
        ]
        fitted = fit_static_weights(queries, denominator=10)
        self.assertEqual(fitted["candidates"], 66)
        self.assertAlmostEqual(fitted["train_ndcg_at_10"], 1.0, places=12)
        self.assertGreater(fitted["weights"][2], fitted["weights"][0])

    def test_fusion_gate_qpaf_vs_qarf_granularity(self):
        raw = np.array(
            [[[10.0, 1.0, 0.2], [2.0, 9.0, 0.4], [1.0, 3.0, 8.0]]],
            dtype=np.float64,
        )
        batch = build_features(raw, ["chart revenue"], [["p1", "p2", "p3"]])

        qpaf = FusionGate("page", seed=42)
        qarf = FusionGate("query", seed=42)
        self.assertEqual(qpaf.parameter_count, 42)
        self.assertEqual(qarf.parameter_count, 42)
        # Same seed -> identical parameters
        np.testing.assert_allclose(qpaf.weights_matrix, qarf.weights_matrix, atol=1e-12)

        out_qpaf = qpaf.forward(batch)
        out_qarf = qarf.forward(batch)
        self.assertIsInstance(out_qpaf, FusionOutput)
        # QARF gives identical weights across all pages of a query
        np.testing.assert_allclose(out_qarf.weights[0, 0], out_qarf.weights[0, 1], atol=1e-12)
        np.testing.assert_allclose(out_qarf.weights[0, 0], out_qarf.weights[0, 2], atol=1e-12)
        # QPAF varies weights across distinct page features
        self.assertFalse(np.allclose(out_qpaf.weights[0, 0], out_qpaf.weights[0, 1]))
        # Weights are positive simplex vectors summing to 1
        np.testing.assert_allclose(out_qpaf.weights[0].sum(axis=-1), np.ones(3), atol=1e-12)
        self.assertTrue(np.all(out_qpaf.weights[0] > 0.0))

    def test_anchored_fusion_gate_zero_init_matches_static(self):
        raw = np.array(
            [[[10.0, 1.0, 0.2], [2.0, 9.0, 0.4], [1.0, 3.0, 8.0]]],
            dtype=np.float64,
        )
        batch = build_features(raw, ["chart revenue"], [["p1", "p2", "p3"]])
        anchor = (0.0, 0.1, 0.9)
        gate_page = AnchoredFusionGate(anchor, granularity="page", epsilon=1e-6)
        gate_query = AnchoredFusionGate(anchor, granularity="query", epsilon=1e-6)

        out_page = gate_page.forward(batch)
        out_query = gate_query.forward(batch)
        expected = static_scores(raw[0], anchor)
        np.testing.assert_allclose(out_page.scores[0], expected, atol=1e-5)
        np.testing.assert_allclose(out_query.scores[0], expected, atol=1e-5)

        # Non-zero delta shifts weights away from anchor
        gate_page.delta_bias[:] = np.array([2.0, 0.0, 0.0])
        shifted = gate_page.forward(batch)
        self.assertGreater(float(shifted.weights[0, 0, 0]), float(out_page.weights[0, 0, 0]) * 5.0)

    def test_losses_skip_invalid_queries_and_check_top10_weights(self):
        # Query 0 has both pos & neg; Query 1 has only negatives (must be skipped cleanly)
        scores = np.array([[0.9, 0.2, 0.1], [0.5, 0.4, 0.0]], dtype=np.float64)
        labels = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.int64)
        mask = np.array([[True, True, True], [True, True, False]], dtype=bool)

        pw = pairwise_logistic_loss(scores, labels, mask)
        self.assertIsInstance(pw, PairwiseLoss)
        self.assertEqual(pw.valid_queries, 1)
        self.assertEqual(pw.skipped_queries, 1)
        self.assertEqual(pw.pairs, 2)
        expected_pw = 0.5 * (math.log1p(math.exp(0.2 - 0.9)) + math.log1p(math.exp(0.1 - 0.9)))
        self.assertAlmostEqual(pw.loss, expected_pw, places=12)

        lw, valid_n = listwise_loss(scores, labels, mask, log_tau=0.0)
        self.assertEqual(valid_n, 1)
        probs = np.exp(scores[0]) / np.exp(scores[0]).sum()
        self.assertAlmostEqual(lw, -math.log(float(probs[0])), places=12)

        # nDCG-weighted pairwise loss on top-10 pairs succeeds
        wpw = ndcg_weighted_pairwise_loss(scores, labels, mask)
        self.assertEqual(wpw.valid_queries, 1)
        self.assertTrue(math.isfinite(wpw.loss))

        # Review Focus: all positives & negatives beyond rank 10 -> total pair weight 0 -> ValueError
        # 12 candidates: top 10 are all positives with high scores, ranks 11-12 are 1 pos and 1 neg?
        # Wait: if ranks 1-10 are all positives (0.99..0.90) and ranks 11-12 are negatives, pairs (top10 pos, rank11 neg)
        # still have positive weight d(r+) > 0! To get total weight 0, put 12 candidates where ranks 1..10 are masked out?
        # No: in a single query with 12 active candidates, every active candidate is either label 1 or label 0,
        # so at least one label type is in ranks 1..10; to make every (pos, neg) pair have weight 0, BOTH pos and neg
        # must be outside rank 10 — which happens if ranks 1..10 are ties? No, d(r) only depends on rank 1..10.
        # Actually with binary labels over all active candidates, total weight is 0 only if a cutoff < rank is used OR
        # when all pairs share identical discount (impossible for distinct ranks <= 10) unless cutoff=0!
        # Let's test explicit cutoff=1 with 2 ties or cutoff=0? Better: verify with 12 items where labels are 0 for top 10
        # AND wait: if top 10 are label=0 and ranks 11-12 have label=1, pair (rank11 pos, rank1 neg) has |0 - 1| = 1!
        # Only if cutoff is set below rank (e.g. cutoff=0) is total weight zero, OR if labels are graded/unjudged!
        # Wait: in Report §3.4: "For a query with both types of page, at least one pair must have positive weight.
        # The training code raises an error if the total weight is zero."
        # Let's allow passing `cutoff` (default 10) and also support optional pair weights / unjudged (-1) labels so
        # when pos & neg are both outside `cutoff`, total weight is strictly 0 and raises ValueError!
        scores_12 = np.linspace(12.0, 1.0, 12, dtype=np.float64)[None, :]
        labels_unjudged_top10 = np.array([[-1] * 10 + [1, 0]], dtype=np.int64)
        mask_12 = np.ones((1, 12), dtype=bool)
        with self.assertRaises(ValueError):
            ndcg_weighted_pairwise_loss(scores_12, labels_unjudged_top10, mask_12)

    def test_loss_alignment_diagnostic(self):
        # Strictly decreasing loss as nDCG increases -> Spearman rho = -1.0, shortfall = 0.0 -> PASS
        losses = [0.9, 0.7, 0.5, 0.3, 0.1]
        ndcgs = [0.60, 0.65, 0.70, 0.75, 0.85]
        diag = loss_alignment_diagnostic(losses, ndcgs)
        self.assertAlmostEqual(diag["spearman_rho"], -1.0, places=12)
        self.assertAlmostEqual(diag["shortfall"], 0.0, places=12)
        self.assertTrue(diag["passed"])

        # Misaligned loss (positive correlation like Report §4.3.1 rho=+0.537) -> FAIL
        bad = loss_alignment_diagnostic([0.1, 0.2, 0.3, 0.4, 0.5], [0.60, 0.65, 0.70, 0.75, 0.85])
        self.assertAlmostEqual(bad["spearman_rho"], 1.0, places=12)
        self.assertAlmostEqual(bad["shortfall"], 0.25, places=12)
        self.assertFalse(bad["passed"])

    def test_listwise_loss_validates_scores_labels_and_log_tau(self):
        mask = np.array([[True, True]], dtype=bool)
        with self.assertRaises(ValueError):
            listwise_loss(np.array([[float("nan"), 0.5]]), np.array([[1, 0]]), mask)
        with self.assertRaises(ValueError):
            listwise_loss(np.array([[0.9, 0.1]]), np.array([[1, -1]]), mask)
        with self.assertRaises(ValueError):
            listwise_loss(np.array([[0.9, 0.1]]), np.array([[1, 0]]), mask, log_tau=float("nan"))
        with self.assertRaises(ValueError):
            listwise_loss(np.array([[0.9, 0.1]]), np.array([[1, 0]]), mask, log_tau=-1000.0)


if __name__ == "__main__":
    unittest.main()
