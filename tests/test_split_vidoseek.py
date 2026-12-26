from collections import Counter
from importlib.util import find_spec
import unittest


class TestViDoSeekSplit(unittest.TestCase):
    def test_connected_queries_stay_together_and_keep_their_judgments(self):
        self.assertIsNotNone(find_spec("experiments.split_vidoseek"), "Split generator is missing")
        from experiments.split_vidoseek import build_clean_split, partition_qrels

        linked_examples = [
            ("family_0", "a", "A question"),
            ("other_0", "a", "A different question on the same PDF"),
            ("family_1", "b", "Shared wording"),
            ("duplicate_0", "c", "  SHARED WORDING  "),
            ("positive_0", "c", "A question with evidence in another PDF"),
            ("evidence_0", "d", "A question sourced from the evidence PDF"),
        ]
        independent_examples = [
            (f"independent{i}_0", f"independent{i}", f"Independent question {i}")
            for i in range(12)
        ]
        examples = linked_examples + independent_examples
        items = [
            {"uid": uid, "query": query, "meta_info": {"file_name": f"{doc}.pdf"}}
            for uid, doc, query in examples
        ]
        qrels = {uid: {f"{doc}_page_0001": 1} for uid, doc, _ in examples}
        qrels["other_0"] = {"e_page_0001": 1}
        qrels["positive_0"] = {"d_page_0001": 1}

        split = build_clean_split(items, qrels)
        self.assertEqual(split, build_clean_split(list(reversed(items)), qrels))
        self.assertEqual(split["component_count"], 13)

        assignments = split["splits"]
        self.assertEqual(set(assignments), {"train_clean", "val_clean", "test_clean"})
        self.assertTrue(all(assignments.values()))
        self.assertEqual(
            Counter(uid for ids in assignments.values() for uid in ids),
            Counter(qrels.keys()),
        )
        linked_queries = {uid for uid, _, _ in linked_examples}
        linked_destinations = {
            name for name, ids in assignments.items() if not linked_queries.isdisjoint(ids)
        }
        self.assertEqual(len(linked_destinations), 1)
        linked_document_destinations = {
            split["doc_to_split"][doc] for doc in ("a", "b", "c", "d", "e")
        }
        self.assertEqual(linked_document_destinations, linked_destinations)

        expected_qrels = {
            name: {uid: qrels[uid] for uid in ids} for name, ids in assignments.items()
        }
        self.assertEqual(partition_qrels(qrels, assignments), expected_qrels)
