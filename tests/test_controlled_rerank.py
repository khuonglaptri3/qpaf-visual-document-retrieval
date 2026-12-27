import unittest
from importlib.util import find_spec


class TestControlledRerank(unittest.TestCase):
    def test_shortlist_and_prior_change_independently(self):
        self.assertIsNotNone(find_spec("experiments.controlled_rerank"))
        from experiments.controlled_rerank import compare_shortlists

        rows = compare_shortlists(
            ["a", "b", "c"],
            [0.9, 0.5, 0.1],
            [0.2, 0.4, 0.9],
            {"a": 0.0, "b": 1.0, "c": 3.0},
            lam=0.4,
            k=2,
        )

        self.assertEqual(rows["static"], ["a", "b"])
        self.assertEqual(rows["static_qwen_on_static_top_k"], ["a", "b"])
        self.assertEqual(rows["qpaf_qwen_on_static_top_k"], ["b", "a"])
        self.assertEqual(rows["static_qwen_on_qpaf_top_k"], ["b", "c"])
        self.assertEqual(rows["qpaf_qwen_on_qpaf_top_k"], ["c", "b"])
