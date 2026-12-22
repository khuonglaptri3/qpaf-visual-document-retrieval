"""Unit tests for qpaf.rerank (Report §3.5 Table 3.3, §3.7.3)."""
import unittest

import numpy as np

from qpaf.rerank import (
    LAMBDAS,
    QWEN_PREFIX,
    QWEN_SUFFIX,
    RERANKER_SPECS,
    TOP_K,
    aggregate_document_scores,
    document_of,
    encode_qwen_pair_ids,
    fit_lambda,
    format_qwen_prompt,
    interpolate_scores,
    select_top_k,
    top_kd_loss,
)


class TestRerank(unittest.TestCase):
    def test_select_top_k_and_interpolation_offset(self):
        self.assertEqual(TOP_K, 20)
        self.assertEqual(len(LAMBDAS), 11)
        page_ids = ["doc_0", "doc_1", "doc_2", "doc_3"]
        first = np.array([0.9, 0.8, 0.5, 0.2], dtype=np.float64)
        # Top-2 shortlist = [0, 1]; reranker reverses them (index 1 > index 0)
        rerank = {0: 1.0, 1: 5.0}

        # lambda = 0 preserves initial ranking within shortlist and puts top-k in [2, 3]
        s0 = interpolate_scores(first, page_ids, rerank, lam=0.0, k=2)
        self.assertAlmostEqual(float(s0[0]), 3.0, places=12)
        self.assertAlmostEqual(float(s0[1]), 2.0, places=12)
        self.assertAlmostEqual(float(s0[2]), 0.5, places=12)
        self.assertAlmostEqual(float(s0[3]), 0.2, places=12)

        # lambda = 1 orders shortlist purely by reranker score while keeping them above non-shortlisted pages
        s1 = interpolate_scores(first, page_ids, rerank, lam=1.0, k=2)
        self.assertAlmostEqual(float(s1[1]), 3.0, places=12)
        self.assertAlmostEqual(float(s1[0]), 2.0, places=12)
        self.assertGreater(float(s1[0]), float(s1[2]))

        # Review Focus: candidate list shorter than k=20 reranks all available candidates cleanly
        all_rerank = {i: float(i) for i in range(4)}
        s_short = interpolate_scores(first, page_ids, all_rerank, lam=0.5, k=20)
        self.assertTrue(np.all((s_short >= 2.0) & (s_short <= 3.0)))

    def test_interpolate_scores_strict_missing_key(self):
        # Review Focus: missing reranker score in top-k raises KeyError (never silent 0)
        with self.assertRaises(KeyError):
            interpolate_scores([0.9, 0.8, 0.1], ["p0", "p1", "p2"], {0: 1.0}, lam=0.8, k=2)

    def test_fit_lambda_tie_prefers_smaller_lambda(self):
        queries = [
            {"page_ids": ["p0", "p1"], "labels": [1, 0], "relevant_total": 1},
        ]
        # Both first-stage and reranker agree p0 > p1, so all lambdas tie at nDCG@10 = 1.0 -> picks 0.0
        first = [np.array([0.9, 0.1])]
        rerank = [{0: 5.0, 1: 1.0}]
        self.assertEqual(fit_lambda(queries, first, rerank, k=2), 0.0)

        # Reranker fixes first-stage mistake -> needs lambda > 0.5 (picks smallest winning lambda = 0.6)
        rerank_fix = [{0: 0.0, 1: 1.0}]
        queries_fix = [{"page_ids": ["p0", "p1"], "labels": [0, 1], "relevant_total": 1}]
        self.assertAlmostEqual(fit_lambda(queries_fix, first, rerank_fix, k=2), 0.6, places=12)

    def test_document_aggregation_and_invalid_page_id(self):
        self.assertEqual(document_of("reportA_page3"), "reportA")
        self.assertEqual(document_of("2024_esg_doc_12"), "2024_esg_doc")
        with self.assertRaises(ValueError):
            document_of("noseparator")
        with self.assertRaises(ValueError):
            document_of("_leadingonly")

        docs, doc_scores = aggregate_document_scores(
            ["docB_1", "docA_2", "docA_1", "docB_2"],
            [0.3, 0.9, 0.4, 0.7],
        )
        self.assertEqual(docs, ["docA", "docB"])
        np.testing.assert_allclose(doc_scores, [0.9, 0.7], atol=1e-12)

    def test_top_kd_loss_and_reranker_specs(self):
        # Identical distributions yield 0 KL loss
        self.assertAlmostEqual(top_kd_loss([1.0, 2.0, 0.5], [1.0, 2.0, 0.5], temperature=1.0), 0.0, places=12)
        loss_t1 = top_kd_loss([0.0, 0.0], [2.0, 0.0], temperature=1.0)
        loss_t2 = top_kd_loss([0.0, 0.0], [2.0, 0.0], temperature=2.0)
        self.assertGreater(loss_t1, 0.0)
        self.assertGreater(loss_t2, 0.0)

        # Prompt format contains query and document
        prompt = format_qwen_prompt("What is revenue?", "Annual revenue is $14B.")
        self.assertIn("What is revenue?", prompt)
        self.assertIn("Annual revenue is $14B.", prompt)

        # Registry covers all Table 3.3 models
        for key in (
            "bge-reranker-v2-m3",
            "qwen3-reranker-0.6b",
            "qwen3-reranker-4b",
            "kev-0.8b",
            "nano-jev",
            "rsi-jev-2b",
            "kalm-reranker-nano",
            "kalm-reranker-small",
        ):
            self.assertIn(key, RERANKER_SPECS)

    def test_top_kd_loss_rejects_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            top_kd_loss([float("nan"), 1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            top_kd_loss([1.0, 2.0], [float("inf"), 1.0])

    def test_interpolate_scores_rejects_out_of_unit_interval(self):
        with self.assertRaises(ValueError):
            interpolate_scores([10.0, 5.0, 3.0], ["p0", "p1", "p2"], {0: 1.0, 1: 2.0}, lam=0.5, k=2)
        with self.assertRaises(ValueError):
            interpolate_scores([-0.2, 0.5, 0.8], ["p0", "p1", "p2"], {1: 1.0, 2: 2.0}, lam=0.5, k=2)

    def test_encode_qwen_pair_ids_preserves_suffix_under_truncation(self):
        class _CharTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(ch) for ch in text]

        tok = _CharTokenizer()
        prefix_ids = tok.encode(QWEN_PREFIX, add_special_tokens=False)
        suffix_ids = tok.encode(QWEN_SUFFIX, add_special_tokens=False)
        max_len = len(prefix_ids) + len(suffix_ids) + 40
        ids = encode_qwen_pair_ids(tok, "short query", "X" * 500, max_length=max_len)
        self.assertLessEqual(len(ids), max_len)
        self.assertEqual(ids[: len(prefix_ids)], prefix_ids)
        self.assertEqual(ids[-len(suffix_ids) :], suffix_ids)


if __name__ == "__main__":
    unittest.main()
