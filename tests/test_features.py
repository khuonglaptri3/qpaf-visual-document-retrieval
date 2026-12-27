"""Unit tests for qpaf.features (Report §2.2, §3.2, §3.3.1 Table 3.1)."""
import math
import unittest

import numpy as np

from qpaf.features import (
    FEATURE_NAMES,
    FeatureBatch,
    bm25_scores,
    build_features,
    dense_cosine_score,
    maxsim_score,
    minmax_normalize,
)


class TestFeatures(unittest.TestCase):
    def test_bm25_positive_idf_and_tokenization(self):
        docs = [
            "Healthfirst annual revenue $14 billion",
            "Annual report overview",
            "Hydrogen cost table 2016",
        ]
        scores = bm25_scores(["Healthfirst revenue", ""], docs, k1=1.2, b=0.75)
        self.assertEqual(scores.shape, (2, 3))
        # Exact Robertson positive IDF for a term appearing in 1 of 3 docs:
        # idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 2.5 / 1.5)
        idf = math.log1p((3 - 1 + 0.5) / (1 + 0.5))
        lengths = np.array([5.0, 3.0, 4.0])
        avg_len = lengths.mean()
        tf = 1.0
        expected_term = idf * tf * (1.2 + 1.0) / (tf + 1.2 * (1 - 0.75 + 0.75 * 5.0 / avg_len))
        self.assertAlmostEqual(float(scores[0, 0]), 2.0 * expected_term, places=12)
        self.assertEqual(float(scores[0, 1]), 0.0)
        self.assertTrue(np.all(scores[1] == 0.0))
        # Empty corpus yields zero matrix cleanly
        empty_scores = bm25_scores(["revenue"], ["", ""], k1=1.2, b=0.75)
        self.assertTrue(np.all(empty_scores == 0.0))

    def test_minmax_normalize_standard_and_zero_span(self):
        # Worked example from Report §2.4: min=2, max=10, raw=8 -> 0.75
        raw = np.array([[2.0, 5.0], [8.0, 5.0], [10.0, 5.0]], dtype=np.float64)
        norm = minmax_normalize(raw)
        np.testing.assert_allclose(norm[:, 0], [0.0, 0.75, 1.0], atol=1e-12)
        np.testing.assert_allclose(norm[:, 1], [0.0, 0.0, 0.0], atol=1e-12)

    def test_build_features_table31_order_and_tiebreak(self):
        self.assertEqual(len(FEATURE_NAMES), 13)
        self.assertEqual(
            FEATURE_NAMES,
            (
                "score_bm25", "score_dense", "score_visual",
                "rr_bm25", "rr_dense", "rr_visual",
                "gap_bm25", "gap_dense", "gap_visual",
                "disagreement_bm25_dense", "disagreement_bm25_visual",
                "disagreement_dense_visual", "query_length",
            ),
        )
        # Tied BM25 scores (10.0 vs 10.0) break ties by ascending page_id ("p1" < "p2")
        raw = np.array(
            [[[10.0, 0.2, 1.0], [10.0, 0.8, 5.0], [2.0, 0.5, 3.0]]],
            dtype=np.float64,
        )
        long_query = " ".join(["word"] * 80)  # exceeds cap of 64
        batch = build_features(raw, [long_query], [["p2", "p1", "p3"]], query_length_cap=64)
        self.assertIsInstance(batch, FeatureBatch)
        self.assertEqual(batch.values.shape, (1, 3, 13))
        self.assertEqual(batch.scores.shape, (1, 3, 3))
        # Normalized scores
        np.testing.assert_allclose(batch.scores[0, :, 0], [1.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(batch.scores[0, :, 1], [0.0, 1.0, 0.5], atol=1e-12)
        np.testing.assert_allclose(batch.scores[0, :, 2], [0.0, 1.0, 0.5], atol=1e-12)
        # Reciprocal ranks for BM25: "p1" (index 1) gets rank 1 -> 1.0; "p2" (index 0) gets rank 2 -> 0.5
        self.assertAlmostEqual(float(batch.values[0, 1, 3]), 1.0, places=12)
        self.assertAlmostEqual(float(batch.values[0, 0, 3]), 0.5, places=12)
        self.assertAlmostEqual(float(batch.values[0, 2, 3]), 1.0 / 3.0, places=12)
        # Top-2 gaps shared by all candidates: bm25=0.0, dense=0.5, visual=0.5
        np.testing.assert_allclose(batch.values[0, 0, 6:9], [0.0, 0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(batch.values[0, 1, 6:9], [0.0, 0.5, 0.5], atol=1e-12)
        # Pairwise disagreements for candidate 0 (scores [1.0, 0.0, 0.0]): |1-0|, |1-0|, |0-0|
        np.testing.assert_allclose(batch.values[0, 0, 9:12], [1.0, 1.0, 0.0], atol=1e-12)
        # Query length capped at 64/64 = 1.0
        np.testing.assert_allclose(batch.values[0, :, 12], [1.0, 1.0, 1.0], atol=1e-12)

    def test_build_features_single_candidate_and_padding_mask(self):
        raw = np.array([[[4.0, 7.0, 9.0], [99.0, 99.0, 99.0]]], dtype=np.float64)
        mask = np.array([[True, False]], dtype=bool)
        batch = build_features(raw, ["revenue forecast"], [["doc_1", ""]], mask=mask)
        # Single candidate: normalized scores 0.0, reciprocal ranks 1.0, gaps 0.0, query_length 2/64
        np.testing.assert_allclose(batch.values[0, 0, 0:3], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(batch.values[0, 0, 3:6], [1.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(batch.values[0, 0, 6:9], [0.0, 0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(batch.values[0, 0, 12]), 2.0 / 64.0, places=12)
        # Padded slot must remain strictly zero
        np.testing.assert_allclose(batch.values[0, 1], np.zeros(13), atol=1e-12)
        np.testing.assert_allclose(batch.scores[0, 1], np.zeros(3), atol=1e-12)

    def test_dense_cosine_and_maxsim_channels(self):
        # §2.3.1 BGE-M3 dense cosine similarity
        sims = dense_cosine_score(np.array([3.0, 4.0]), np.array([[3.0, 4.0], [-4.0, 3.0]]))
        np.testing.assert_allclose(sims, [1.0, 0.0], atol=1e-12)

        # §2.3.2 ColQwen2.5 late-interaction MaxSim: sum_i max_j (u_i · v_j)
        u = np.array([[1.0, 0.0], [0.0, 2.0]])          # 2 query tokens
        v = np.array([[0.5, 0.0], [2.0, 1.0], [0.0, 3.0]])  # 3 page patches
        # token 0 max = max(0.5, 2.0, 0.0) = 2.0; token 1 max = max(0.0, 2.0, 6.0) = 6.0 -> sum = 8.0
        self.assertAlmostEqual(maxsim_score(u, v), 8.0, places=12)
        with self.assertRaises(ValueError):
            maxsim_score(np.zeros((0, 2)), v)

    def test_build_features_rejects_nonfinite_and_duplicate_page_ids(self):
        bad_raw = np.array([[[math.nan, 1.0, 2.0]]], dtype=np.float64)
        with self.assertRaises(ValueError):
            build_features(bad_raw, ["q"], [["p1"]])
        dup_raw = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float64)
        with self.assertRaises(ValueError):
            build_features(dup_raw, ["q"], [["p1", "p1"]])


if __name__ == "__main__":
    unittest.main()
