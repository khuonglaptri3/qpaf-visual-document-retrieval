import unittest

import numpy as np

from experiments.modal import stage1_extract
from qpaf import features


class Stage1CandidatesTests(unittest.TestCase):
    def test_top_k_union_breaks_ties_by_page_id_and_returns_raw_row_indices(self):
        page_ids = ["c", "b", "a", "d"]
        raw = np.array([[0, 5, 1], [7, 1, 8], [7, 0, 3], [1, 2, 2]])

        selected = features.select_candidates(raw, page_ids, top_k=1)

        self.assertEqual([page_ids[i] for i in selected], ["a", "b", "c"])
        np.testing.assert_array_equal(raw[selected], [[7, 0, 3], [7, 1, 8], [0, 5, 1]])

    def test_expansion_uses_full_corpus_rrf_and_keeps_the_three_k_cap(self):
        page_ids = ["a_page_0001", "b_page_0001", "d_page_0001", "d_page_0002", "c_page_0001", "e_page_0001"]
        # d's best page ranks second in every channel and so beats either top-1 winner.
        raw = np.array([[6, 6, 1], [1, 1, 6], [5, 5, 5], [4, 4, 4], [3, 3, 3], [2, 2, 2]])

        base = features.select_candidates(raw, page_ids, top_k=1)
        expanded = features.select_candidates(raw, page_ids, top_k=1, expand_document=True)

        self.assertEqual([page_ids[i] for i in base], ["a_page_0001", "b_page_0001"])
        self.assertEqual([page_ids[i] for i in expanded], ["a_page_0001", "b_page_0001", "d_page_0001"])

    def test_expansion_breaks_best_page_rrf_ties_by_document_id(self):
        page_ids = ["a-extra_page_0001", "a_page_0001", "b_page_0001", "a_page_0002", "a-extra_page_0002"]
        raw = np.array([[5, 4, 3], [3, 5, 4], [4, 3, 5], [2, 2, 2], [1, 1, 1]])

        expanded = features.select_candidates(raw, page_ids, top_k=2, expand_document=True)

        self.assertEqual([page_ids[i] for i in expanded],
                         ["a-extra_page_0001", "a_page_0001", "a_page_0002", "b_page_0001"])

    def test_expansion_keeps_full_union_without_adding_pages(self):
        page_ids = ["a_page_0001", "b_page_0001", "c_page_0001", "a_page_0002"]
        raw = np.array([[4, 3, 3], [1, 4, 2], [2, 1, 4], [3, 2, 1]])

        expanded = features.select_candidates(raw, page_ids, top_k=1, expand_document=True)

        self.assertEqual([page_ids[i] for i in expanded], ["a_page_0001", "b_page_0001", "c_page_0001"])

    def test_visual_channel_scores_ragged_precomputed_embeddings(self):
        queries = ["first", "second"]
        query_vectors = [[[1, 0], [0, 1]], [[-1, -1]]]
        page_vectors = [[[2, 1], [1, 3]], [[-2, -1]]]

        scores = stage1_extract.score_stage1_visual_channel(
            queries, query_vectors=query_vectors, page_vectors=page_vectors,
        )

        self.assertEqual(scores["colqwen25"], [[5.0, -3.0], [-3.0, 3.0]])
