"""CPU checks for the defense gate and calibration protocols."""
import math
import unittest

import numpy as np

from experiments.modal import train_gates
from qpaf import rerank

try:
    import torch
except (ImportError, OSError):
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch dependency is required")
class TestGateTraining(unittest.TestCase):
    def test_pairwise_loss_averages_pairs_then_queries(self):
        scores = torch.tensor(
            [[0.8, 0.3, 0.5, 8.0], [0.1, 0.8, 0.9, -8.0], [0.2, 0.5, 0.8, 2.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        labels = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        mask = torch.tensor([[True, True, True, False], [True, True, False, False], [True, True, True, False]])
        first_query = (math.log1p(math.exp(-0.5)) + math.log1p(math.exp(-0.3))) / 2
        second_query = math.log1p(math.exp(0.7))

        loss = train_gates.pairwise_training_loss(scores, labels, mask)
        self.assertAlmostEqual(loss.item(), (first_query + second_query) / 2)
        loss.backward()
        self.assertLess(scores.grad[0, 0].item(), 0.0)
        self.assertTrue((scores.grad[~mask] == 0).all())
        self.assertTrue((scores.grad[2] == 0).all())

    def test_original_returns_best_validation_epoch_and_uses_full_qrels_count(self):
        training = {
            "raw_scores": [[[0, 1, 0], [1, 0, 1]]],
            "query_texts": ["training question"],
            "page_ids": [["p0", "p1"]],
            "labels": [[1, 0]],
        }
        validation = {
            **training,
            "query_texts": ["validation question"],
            "labels": [[0, 1]],
            "relevant_totals": [2],
        }
        first = train_gates.train_gate(training, validation, granularity="query", epochs=1)
        result = train_gates.train_gate(training, validation, granularity="query")
        reversed_validation = {**validation, "labels": [[1, 0]]}
        alternative = train_gates.train_gate(training, reversed_validation, granularity="query")

        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual(len(result["validation_ndcg_at_10"]), 20)
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(result["validation_ndcg_at_10"][0], 1 / (1 + discount))
        self.assertAlmostEqual(result["validation_ndcg_at_10"][-1], discount / (1 + discount))
        self.assertEqual(result["final_loss"], alternative["final_loss"])
        self.assertGreater(alternative["best_epoch"], 1)
        torch.testing.assert_close(result["state_dict"], first["state_dict"])

    def test_anchored_call_without_validation_uses_listwise_loss(self):
        training = {
            "raw_scores": [[[2, 2, 2], [1, 1, 1], [0, 0, 0]]],
            "query_texts": ["a question"],
            "page_ids": [["p0", "p1", "p2"]],
            "labels": [[1, 1, 0]],
        }
        result = train_gates.train_gate(training, kind="anchored", epochs=1)
        self.assertAlmostEqual(result["final_loss"], math.log1p(1 / (math.e + math.exp(0.5))))


class TestLambdaCalibration(unittest.TestCase):
    def test_five_fold_lambdas_exclude_the_held_out_labels(self):
        queries = [
            {"query_id": qid, "page_ids": ["p0", "p1"], "labels": labels, "relevant_total": 1}
            for qid, labels in zip(
                ["q28", "q2", "q10", "q1", "q0"], [[0, 1], [0, 1], [0, 1], [1, 0], [1, 0]]
            )
        ]
        first = [[1, 0]] * 5
        tables = [{0: 0, 1: 1}] * 5
        result = rerank.fit_lambda_oof(queries, first, tables)

        self.assertEqual(result["fold"], [0, 1, 2, 3, 4])
        self.assertEqual(result["fold_lambda"], [0.0, 0.0, 0.0, 0.6, 0.6])
        self.assertEqual(rerank.fit_lambda(queries, first, tables), 0.6)
        np.testing.assert_allclose(result["per_query_ndcg_at_10"], [1 / math.log2(3)] * 5)

        revised = [{**queries[0], "labels": [1, 0]}, *queries[1:]]
        after = rerank.fit_lambda_oof(revised[::-1], first, tables)
        self.assertEqual(after["fold_lambda"][0], result["fold_lambda"][0])
        self.assertEqual(after["per_query_ndcg_at_10"][-1], 1.0)
        self.assertEqual(rerank.fit_lambda_oof(queries[::-1], first, tables)["fold_lambda"], result["fold_lambda"])


if __name__ == "__main__":
    unittest.main()
