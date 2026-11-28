"""Adaptive contracts over synthetic candidate pools."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qpaf.adaptive import contracts, data
from qpaf.jev.contracts import write_json


def bundle_fixture():
    pages = ["far-top", "sibling", "far-mid", "negative", "far-low", "positive", "other-positive"]
    return {
        "dataset": "test-fixture",
        "synthetic": True,
        "top_k": 7,
        "queries": {"q": "question", "holdout": "another question"},
        "pages": {page: page for page in pages + ["holdout-page"]},
        "pairs": [["q", page] for page in pages] + [["holdout", "holdout-page"]],
        "doc_ids": {
            **{page: page for page in pages + ["holdout-page"]},
            "sibling": "positive",
        },
        "query_groups": {"q": "train-family", "holdout": "holdout-family"},
        "roles": {"q": "train", "holdout": "test"},
    }


def action_fixture(digest="a" * 64):
    return {
        "schema_version": 1,
        "action": "T",
        "pairs_sha256": digest,
        "scores": [10, 9, 8, 7, 6, 5, 4, 8],
        "cost_ms": {"q": 3.5, "holdout": 4},
        "manifest": {
            "model_id": "test-teacher", "revision": "v1",
            "synthetic": True, "timing_kind": "assumed",
        },
    }


class BundleTests(unittest.TestCase):
    def test_assignment_maps_cover_exactly_the_identified_items(self):
        for field, missing in (("doc_ids", "sibling"), ("query_groups", "q"), ("roles", "holdout")):
            bundle = bundle_fixture()
            with self.subTest(field=field):
                del bundle[field][missing]
                with self.assertRaisesRegex(ValueError, field):
                    contracts.validate_bundle(bundle)
                bundle[field]["unexpected"] = "train"
                with self.assertRaisesRegex(ValueError, field):
                    contracts.validate_bundle(bundle)

    def test_query_family_cannot_span_roles(self):
        bundle = bundle_fixture()
        bundle["query_groups"]["holdout"] = "train-family"
        with self.assertRaisesRegex(ValueError, "group"):
            contracts.validate_bundle(bundle)

    def test_distinct_pages_of_one_document_cannot_span_roles(self):
        bundle = bundle_fixture()
        bundle["doc_ids"]["holdout-page"] = "positive"
        with self.assertRaisesRegex(ValueError, "document"):
            contracts.validate_bundle(bundle)

    def test_legacy_test_partition_cannot_be_reclassified_for_training(self):
        bundle = bundle_fixture()
        bundle["partition"] = "test"
        with self.assertRaisesRegex(ValueError, "partition"):
            contracts.validate_bundle(bundle)

    def test_prepare_checks_role_assignments_before_writing(self):
        bundle = bundle_fixture()
        maps = [bundle.pop(key) for key in ("doc_ids", "query_groups", "roles")]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / name for name in ("source.json", "documents.json", "groups.json", "roles.json")]
            for path, payload in zip(paths, [bundle, *maps]):
                write_json(path, payload)
            target = root / "prepared"
            prepared = data.prepare(*paths, target)
            self.assertEqual(contracts.load_bundle(target / "pairs.json"), prepared)
            self.assertEqual(prepared["pairs"], bundle["pairs"])
            before = (target / "pairs.json").read_bytes()

            write_json(paths[2], {"q": "same-family", "holdout": "same-family"})
            with self.assertRaisesRegex(ValueError, "group"):
                data.prepare(*paths, target)
            self.assertEqual((target / "pairs.json").read_bytes(), before)


class ActionTests(unittest.TestCase):
    def test_pair_hash_binds_exact_file_bytes(self):
        with TemporaryDirectory() as folder:
            pairs = Path(folder) / "pairs.json"
            action = Path(folder) / "teacher.json"
            write_json(pairs, bundle_fixture())
            cache = action_fixture(sha256(pairs.read_bytes()).hexdigest())
            write_json(action, cache)
            self.assertEqual(contracts.read_action(action, pairs), cache)
            pairs.write_bytes(pairs.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "pairs_sha256"):
                contracts.read_action(action, pairs)

    def test_score_and_cost_holes_are_rejected(self):
        for field, incomplete in (("scores", [10]), ("cost_ms", {"q": 3.5})):
            cache = action_fixture()
            cache[field] = incomplete
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                contracts.validate_action(cache, bundle_fixture(), "a" * 64)

    def test_nonfinite_scores_or_invalid_costs_are_rejected(self):
        for field, index, value in (
            ("scores", 0, float("nan")), ("cost_ms", "q", float("inf")),
            ("cost_ms", "q", -0.01), ("cost_ms", "q", True),
        ):
            cache = action_fixture()
            cache[field][index] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                contracts.validate_action(cache, bundle_fixture(), "a" * 64)

    def test_action_requires_valid_model_and_timing_provenance(self):
        for field, invalid in (
            ("model_id", ""), ("revision", None), ("timing_kind", "unknown"), ("synthetic", False),
        ):
            cache = action_fixture()
            cache["manifest"][field] = invalid
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                contracts.validate_action(cache, bundle_fixture(), "a" * 64)

    def test_image_hashes_cover_exactly_the_candidate_pages(self):
        bundle = bundle_fixture()
        bundle["pages"]["unused-page"] = ""
        bundle["doc_ids"]["unused-page"] = "unused-doc"
        cache = action_fixture()
        cache["action"] = "I"
        hashes = {page: "e" * 64 for _, page in bundle["pairs"]}
        cache["manifest"]["images_sha256"] = hashes
        self.assertEqual(contracts.validate_action(cache, bundle, "a" * 64), cache)
        for invalid in ({**hashes, "unused-page": "e" * 64}, {**hashes, "sibling": "z" * 64}, {}):
            cache["manifest"]["images_sha256"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "images_sha256"):
                contracts.validate_action(cache, bundle, "a" * 64)


class TrainingGroupTests(unittest.TestCase):
    def setUp(self):
        self.bundle = bundle_fixture()
        self.qrels = {"q": {"positive": 2, "other-positive": 1, "negative": 0, "outside": 3}}

    def make_groups(self, **kwargs):
        return data.training_groups(self.bundle, self.qrels, action_fixture(), **kwargs)

    def test_top_sampling_reserves_pool_positives_before_higher_teacher_scores(self):
        result = self.make_groups(size=4, strategy="top")
        self.assertEqual(result["role"], "train")
        self.assertEqual(result["pairs_sha256"], "a" * 64)
        self.assertEqual([group["query_id"] for group in result["groups"]], ["q"])
        rows = {row["page_id"]: row for row in result["groups"][0]["pages"]}
        self.assertEqual(set(rows), {"far-top", "sibling", "positive", "other-positive"})
        self.assertEqual(rows["positive"], {
            "page_id": "positive", "doc_id": "positive", "text": "positive",
            "teacher_score": 5.0, "relevance": 2.0,
        })
        self.assertEqual(rows["other-positive"]["relevance"], 1.0)

    def test_sibling_sampling_prefers_same_document_with_unknown_relevance(self):
        result = self.make_groups(size=3, strategy="sibling", seed=20)
        rows = {row["page_id"]: row for row in result["groups"][0]["pages"]}
        self.assertEqual(set(rows), {"sibling", "positive", "other-positive"})
        self.assertIsNone(rows["sibling"]["relevance"])

    def test_smaller_pool_is_kept_and_explicit_zero_remains_judged(self):
        rows = self.make_groups()["groups"][0]["pages"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(next(row["relevance"] for row in rows if row["page_id"] == "negative"), 0.0)

    def test_stratified_sampling_is_reproducible_and_covers_score_bands(self):
        first = self.make_groups(size=5, strategy="stratified", seed=23)
        self.assertEqual(first, self.make_groups(size=5, strategy="stratified", seed=23))
        sampled = {row["page_id"] for row in first["groups"][0]["pages"]}
        self.assertTrue(sampled & {"far-top", "sibling"})
        self.assertTrue(sampled & {"far-mid", "negative"})
        self.assertIn("far-low", sampled)
        self.assertTrue({"positive", "other-positive"} <= sampled)

    def test_positive_overflow_cannot_silently_discard_labels(self):
        with self.assertRaisesRegex(ValueError, "positives"):
            self.make_groups(size=1)

    def test_test_role_cannot_produce_training_groups(self):
        with self.assertRaisesRegex(ValueError, "train"):
            self.make_groups(role="test")

    def test_document_label_units_are_rejected_in_training(self):
        self.bundle["units"] = self.bundle["doc_ids"]
        with self.assertRaisesRegex(ValueError, "page"):
            self.make_groups()

    def test_document_label_without_units_is_rejected_in_training(self):
        bundle, _ = data.demo_bundle()
        teacher = action_fixture()
        teacher["scores"] = [0] * len(bundle["pairs"])
        teacher["cost_ms"] = dict.fromkeys(bundle["queries"], 0)
        with self.assertRaisesRegex(ValueError, "page relevance"):
            data.training_groups(bundle, {"q1": {"harbor-report": 2}}, teacher)

    def test_invalid_train_grade_is_rejected(self):
        self.qrels["q"]["sibling"] = -1
        with self.assertRaisesRegex(ValueError, "relevance"):
            self.make_groups()

    def test_demo_has_each_role_and_page_level_judgments(self):
        bundle, qrels = data.demo_bundle()
        self.assertEqual(contracts.validate_bundle(bundle), bundle)
        self.assertTrue(bundle["synthetic"])
        self.assertEqual(set(bundle["roles"].values()), {"train", "development", "calibration", "test"})
        self.assertEqual(set(qrels), set(bundle["queries"]))
        for query, grades in qrels.items():
            with self.subTest(query=query):
                candidates = {page for q, page in bundle["pairs"] if q == query}
                self.assertTrue(any(grades.get(page, 0) > 0 for page in candidates))
                self.assertTrue(candidates - grades.keys())


if __name__ == "__main__":
    unittest.main()
