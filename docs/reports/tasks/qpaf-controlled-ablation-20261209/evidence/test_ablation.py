"""Tests for controlled static vs QPAF + Qwen4B ablation pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

EVIDENCE_DIR = Path(__file__).resolve().parent
if str(EVIDENCE_DIR) not in sys.path:
    sys.path.insert(0, str(EVIDENCE_DIR))

from split_vidoseek import (  # noqa: E402
    EXPECTED_OCR_SHA256,
    EXPECTED_RAW_SCORES_SHA256,
    build_clean_split,
    partition_qrels,
    verify_sha256,
)
from ablation_math import (  # noqa: E402
    bf16_parity_report,
    cache_pair_key,
    minmax,
    ordered_positions,
    resolve_cache,
    score_full_pool,
    score_in_shortlist,
    shortlist_overlap_stats,
    top_k_pages,
    union_shortlists,
)


def _find_input_path(relative_path: str) -> Path:
    """Locate an input file across the worktree or main checkout ancestors."""
    for ancestor in Path(__file__).resolve().parents:
        candidate = ancestor / relative_path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not locate input path: {relative_path}")


class TestCleanSplit(unittest.TestCase):
    """Task 1: M2.8/M2.6 SHA-256 verification and clean document-disjoint split."""

    def test_verify_sha256_rejects_wrong_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            bad_file = tmp_root / "wrong.bin"
            bad_file.write_bytes(b"not-the-m28-raw-scores-parquet")
            with self.assertRaises(ValueError):
                verify_sha256(bad_file, EXPECTED_RAW_SCORES_SHA256)

            missing_file = tmp_root / "does_not_exist.bin"
            with self.assertRaises(ValueError):
                verify_sha256(missing_file, EXPECTED_RAW_SCORES_SHA256)

            good_bytes = b"exact-payload-for-sha256-check"
            good_file = tmp_root / "good.bin"
            good_file.write_bytes(good_bytes)
            expected = hashlib.sha256(good_bytes).hexdigest()
            self.assertEqual(verify_sha256(good_file, expected), expected)

    def test_clean_split_has_zero_doc_and_family_overlap(self) -> None:
        query_types = ["single_hop", "multi_hop"]
        source_types = ["text", "2d_layout", "table", "chart"]
        items: list[dict] = []
        qrels_all: dict[str, dict[str, int]] = {}

        for doc_idx in range(30):
            doc_id = f"doc_{doc_idx}"
            for q_idx in range(4):
                uid = f"{doc_id}_{q_idx}"
                qtype = query_types[(doc_idx + q_idx) % len(query_types)]
                stype = source_types[(doc_idx * 3 + q_idx) % len(source_types)]
                items.append(
                    {
                        "uid": uid,
                        "query": f"Synthetic question {doc_idx} item {q_idx}?",
                        "meta_info": {
                            "file_name": f"{doc_id}.pdf",
                            "query_type": qtype,
                            "source_type": stype,
                        },
                    }
                )
                qrels_all[uid] = {f"{doc_id}_page_{q_idx + 1:04d}": 1}

        # Create a cross-doc connected component between doc_0 and doc_1 via shared positive page doc.
        qrels_all["doc_0_0"]["doc_1_page_0001"] = 1

        result_a = build_clean_split(items, qrels_all, seed=20261209)
        result_b = build_clean_split(items, qrels_all, seed=20261209)
        self.assertEqual(result_a, result_b)

        splits = result_a["splits"]
        self.assertEqual(set(splits.keys()), {"train_clean", "val_clean", "test_clean"})
        all_qids = [it["uid"] for it in items]
        split_sets = {name: set(qids) for name, qids in splits.items()}
        self.assertEqual(sum(len(s) for s in split_sets.values()), 120)
        self.assertEqual(set().union(*split_sets.values()), set(all_qids))
        self.assertEqual(len(split_sets["train_clean"] & split_sets["val_clean"]), 0)
        self.assertEqual(len(split_sets["train_clean"] & split_sets["test_clean"]), 0)
        self.assertEqual(len(split_sets["val_clean"] & split_sets["test_clean"]), 0)

        doc_of_query = result_a["doc_of_query"]
        docs_by_split = {
            name: {doc_of_query[qid] for qid in qids}
            for name, qids in splits.items()
        }
        families_by_split = {
            name: {qid.rsplit("_", 1)[0] for qid in qids}
            for name, qids in splits.items()
        }
        for left, right in [
            ("train_clean", "val_clean"),
            ("train_clean", "test_clean"),
            ("val_clean", "test_clean"),
        ]:
            self.assertEqual(docs_by_split[left] & docs_by_split[right], set())
            self.assertEqual(families_by_split[left] & families_by_split[right], set())

        # Connected component (doc_0, doc_1) must stay together in a single split.
        self.assertEqual(result_a["doc_to_split"]["doc_0"], result_a["doc_to_split"]["doc_1"])
        self.assertLessEqual(result_a["component_count"], 29)

        partitioned = partition_qrels(qrels_all, splits)
        self.assertEqual(set(partitioned.keys()), {"train_clean", "val_clean", "test_clean"})
        for name, qids in splits.items():
            self.assertEqual(set(partitioned[name].keys()), set(qids))
            for qid in qids:
                self.assertEqual(partitioned[name][qid], qrels_all[qid])
        self.assertEqual(sum(len(d) for d in partitioned.values()), 120)

    def test_clean_split_on_real_vidoseek_inputs(self) -> None:
        raw_scores_path = _find_input_path(".cache/m52-inputs/raw_scores.parquet")
        ocr_path = _find_input_path(
            "results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json"
        )
        vidoseek_path = _find_input_path("data/raw/vidoseek-e91a92b/vidoseek.json")
        bundle_dir = _find_input_path(
            "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle"
        )

        self.assertEqual(
            verify_sha256(raw_scores_path, EXPECTED_RAW_SCORES_SHA256),
            EXPECTED_RAW_SCORES_SHA256,
        )
        self.assertEqual(
            verify_sha256(ocr_path, EXPECTED_OCR_SHA256),
            EXPECTED_OCR_SHA256,
        )

        vidoseek_data = json.loads(vidoseek_path.read_text(encoding="utf-8"))
        items = vidoseek_data["examples"]
        qrels_dev = json.loads((bundle_dir / "qrels_development.json").read_text(encoding="utf-8"))
        qrels_test = json.loads((bundle_dir / "qrels_test_sealed.json").read_text(encoding="utf-8"))
        qrels_all = {**qrels_dev, **qrels_test}

        result = build_clean_split(items, qrels_all, seed=20261209)
        splits = result["splits"]
        total_queries = sum(len(qids) for qids in splits.values())
        self.assertEqual(total_queries, 1142)

        doc_of_query = result["doc_of_query"]
        docs_by_split = {
            name: {doc_of_query[qid] for qid in qids}
            for name, qids in splits.items()
        }
        families_by_split = {
            name: {qid.rsplit("_", 1)[0] for qid in qids}
            for name, qids in splits.items()
        }
        for left, right in [
            ("train_clean", "val_clean"),
            ("train_clean", "test_clean"),
            ("val_clean", "test_clean"),
        ]:
            self.assertEqual(docs_by_split[left] & docs_by_split[right], set())
            self.assertEqual(families_by_split[left] & families_by_split[right], set())

        test_docs = len(docs_by_split["test_clean"])
        test_queries = len(splits["test_clean"])
        self.assertGreaterEqual(test_docs, 50)
        self.assertLessEqual(test_docs, 65)
        self.assertGreaterEqual(test_queries, 180)
        self.assertLessEqual(test_queries, 270)


class TestAblationMath(unittest.TestCase):
    """Task 2: Shortlist union, cache key matching, and separated Table A/B vs F9 ranking math."""

    def test_score_in_shortlist_never_promotes_outside_pages_and_preserves_order_at_lambda_zero(
        self,
    ) -> None:
        import numpy as np

        pages = [f"p{i:02d}" for i in range(30)]
        # Static ranks p00..p19 as top-20 (descending from 0.99 down to 0.70).
        static_scores = np.array([1.0 - 0.01 * i for i in range(30)], dtype=np.float64)
        # QPAF promotes p25 to #1 globally (0.995), while reordering inside p00..p19
        # (reverses p00..p19 relative to static).
        qpaf_scores = np.array([0.05 + 0.01 * i for i in range(30)], dtype=np.float64)
        qpaf_scores[25] = 0.995

        shortlist_static = top_k_pages(pages, static_scores, k=20)
        self.assertEqual(len(shortlist_static), 20)
        self.assertNotIn("p25", shortlist_static)
        self.assertEqual(shortlist_static, pages[:20])

        static_map = dict(zip(pages, static_scores.tolist()))
        qpaf_map = dict(zip(pages, qpaf_scores.tolist()))
        qwen_map = {p: float((i * 7) % 30) - 5.0 for i, p in enumerate(pages)}

        # At lam=0.0, score_in_shortlist on S=top20(static) with QPAF base scores
        # must return ONLY the 20 pages of S (no p25!) in QPAF's exact within-S order,
        # with scores in [0.0, 1.0] (no +2 offset).
        ranked_qpaf_in_s_lam0 = score_in_shortlist(
            shortlist_static, qpaf_map, qwen_map, lam=0.0
        )
        self.assertEqual(len(ranked_qpaf_in_s_lam0), 20)
        self.assertEqual({p for p, _ in ranked_qpaf_in_s_lam0}, set(shortlist_static))
        self.assertNotIn("p25", [p for p, _ in ranked_qpaf_in_s_lam0])
        self.assertEqual([p for p, _ in ranked_qpaf_in_s_lam0], list(reversed(shortlist_static)))
        for _, val in ranked_qpaf_in_s_lam0:
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

        # rerank_by_page=None is allowed at lam=0.0 and produces identical output.
        ranked_none = score_in_shortlist(shortlist_static, qpaf_map, None, lam=0.0)
        self.assertEqual(ranked_none, ranked_qpaf_in_s_lam0)

        # At lam=1.0, static and QPAF produce identical rankings matching pure Qwen inside S.
        ranked_static_lam1 = score_in_shortlist(
            shortlist_static, static_map, qwen_map, lam=1.0
        )
        ranked_qpaf_lam1 = score_in_shortlist(
            shortlist_static, qpaf_map, qwen_map, lam=1.0
        )
        self.assertEqual(ranked_static_lam1, ranked_qpaf_lam1)
        expected_qwen_order = sorted(
            shortlist_static, key=lambda p: (-qwen_map[p], p.encode("utf-8"))
        )
        self.assertEqual([p for p, _ in ranked_static_lam1], expected_qwen_order)

        # Intermediate lam=0.3 uses exact minmax convex combination inside S.
        ranked_lam03 = score_in_shortlist(shortlist_static, qpaf_map, qwen_map, lam=0.3)
        base_s = minmax(np.array([qpaf_map[p] for p in shortlist_static], dtype=np.float64))
        rerank_s = minmax(np.array([qwen_map[p] for p in shortlist_static], dtype=np.float64))
        expected_mix = 0.7 * base_s + 0.3 * rerank_s
        actual_by_page = dict(ranked_lam03)
        for p, exp in zip(shortlist_static, expected_mix.tolist()):
            self.assertAlmostEqual(actual_by_page[p], exp, places=12)

    def test_score_full_pool_matches_f9_formula_and_preserves_full_order_at_lambda_zero(
        self,
    ) -> None:
        import numpy as np

        pages = [f"page_{i:02d}" for i in range(30)]
        base_scores = np.array([0.1 + 0.03 * ((i * 11) % 30) for i in range(30)], dtype=np.float64)
        qwen_map = {p: float(29 - i) * 0.25 for i, p in enumerate(pages)}

        top20 = top_k_pages(pages, base_scores, k=20)
        top20_set = set(top20)
        top_idx = ordered_positions(pages, base_scores)[:20]

        full_lam08 = score_full_pool(pages, base_scores, qwen_map, lam=0.8, k=20)
        self.assertEqual(full_lam08.shape, (30,))
        self.assertEqual(full_lam08.dtype, np.float64)

        expected_top = (
            2.0
            + 0.2 * minmax(base_scores[top_idx])
            + 0.8 * minmax(np.array([qwen_map[pages[i]] for i in top_idx], dtype=np.float64))
        )
        for pos, idx in enumerate(top_idx):
            self.assertGreaterEqual(full_lam08[idx], 2.0)
            self.assertLessEqual(full_lam08[idx], 3.0)
            self.assertAlmostEqual(full_lam08[idx], expected_top[pos], places=12)

        for idx, p in enumerate(pages):
            if p not in top20_set:
                self.assertEqual(full_lam08[idx], base_scores[idx])

        # At lam=0.0, full-pool ranking reproduces exact full-pool ranking of base_scores.
        full_lam0 = score_full_pool(pages, base_scores, None, lam=0.0, k=20)
        self.assertEqual(
            ordered_positions(pages, full_lam0).tolist(),
            ordered_positions(pages, base_scores).tolist(),
        )

        # Constant base and rerank vectors yield finite scores (0.0 minmax, no NaN).
        const_base = np.full(30, 0.5, dtype=np.float64)
        const_rerank = {p: -1.25 for p in pages}
        self.assertTrue(np.array_equal(minmax(const_base), np.zeros(30, dtype=np.float64)))
        full_const = score_full_pool(pages, const_base, const_rerank, lam=0.5, k=20)
        self.assertTrue(np.isfinite(full_const).all())
        self.assertTrue(np.allclose(full_const[:20], 2.0))
        self.assertTrue(np.allclose(full_const[20:], 0.5))

    def test_utf8_tie_breaking_and_union_dedup(self) -> None:
        import numpy as np

        pages = ["\u4e2d", "b", "\u00e9", "a"]
        tied_scores = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        expected_utf8 = ["a", "b", "\u00e9", "\u4e2d"]
        self.assertEqual(top_k_pages(pages, tied_scores, k=4), expected_utf8)

        union = union_shortlists(
            {
                "static": ["b", "a"],
                "qpaf_sa": ["\u4e2d", "b"],
                "qpaf_v1": ["\u00e9", "a"],
            }
        )
        self.assertEqual(union, expected_utf8)

        stats = shortlist_overlap_stats(["a", "b", "c"], ["b", "c", "d", "e"])
        self.assertEqual(stats["shared_count"], 2)
        self.assertEqual(stats["only_a_count"], 1)
        self.assertEqual(stats["only_b_count"], 2)
        self.assertEqual(stats["diff_count"], 1)
        self.assertAlmostEqual(stats["jaccard"], 2 / 5, places=12)

        # Validation errors on missing / non-finite scores and bad inputs.
        with self.assertRaises(ValueError):
            score_in_shortlist(["a", "b"], {"a": 1.0, "b": 0.5}, {"a": 0.2}, lam=0.5)
        with self.assertRaises(ValueError):
            score_in_shortlist(
                ["a", "b"], {"a": 1.0, "b": 0.5}, {"a": 0.2, "b": float("nan")}, lam=0.5
            )
        with self.assertRaises(ValueError):
            score_in_shortlist(["a", "b"], {"a": 1.0, "b": 0.5}, None, lam=0.5)
        with self.assertRaises(ValueError):
            score_in_shortlist(["a", "b"], {"a": 1.0, "b": 0.5}, None, lam=1.5)
        with self.assertRaises(ValueError):
            score_full_pool(
                ["a", "b"],
                np.array([1.0, float("inf")], dtype=np.float64),
                {"a": 0.1, "b": 0.2},
                lam=0.5,
                k=2,
            )
        with self.assertRaises(ValueError):
            ordered_positions(["a", "b"], np.array([1.0], dtype=np.float64))
        with self.assertRaises(ValueError):
            minmax(np.array([0.0, float("nan")], dtype=np.float64))

    def test_cache_key_matching_and_bf16_parity(self) -> None:
        meta = {
            "model": "Qwen/Qwen3-Reranker-4B",
            "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
            "prompt_sha256": "abc123",
            "max_length": 1024,
        }
        queries = {"q1": "What is the revenue?", "q2": "Which chart shows margin?"}
        ocr_v1 = {"p1": "Revenue is 42M.", "p2": "Margin chart on page 2."}
        ocr_v2 = {"p1": "Revenue is 42M.", "p2": "Margin chart on page 2 (edited)."}

        k1 = cache_pair_key(
            meta["model"],
            meta["revision"],
            meta["prompt_sha256"],
            meta["max_length"],
            queries["q1"],
            "p1",
            ocr_v1["p1"],
        )
        k2 = cache_pair_key(
            meta["model"],
            meta["revision"],
            meta["prompt_sha256"],
            meta["max_length"],
            queries["q2"],
            "p2",
            ocr_v1["p2"],
        )
        self.assertEqual(len(k1), 64)
        self.assertNotEqual(k1, k2)

        cache_map = {k1: 2.5, k2: -0.75}
        pairs = [("q1", "p1"), ("q2", "p2"), ("q1", "p2")]

        hits_v1, missing_v1 = resolve_cache(pairs, queries, ocr_v1, cache_map, meta)
        self.assertEqual(hits_v1, {("q1", "p1"): 2.5, ("q2", "p2"): -0.75})
        self.assertEqual(missing_v1, [("q1", "p2")])

        # Changing OCR text for p2 invalidates (q2, p2) cache entry.
        hits_v2, missing_v2 = resolve_cache(pairs, queries, ocr_v2, cache_map, meta)
        self.assertEqual(hits_v2, {("q1", "p1"): 2.5})
        self.assertEqual(missing_v2, [("q2", "p2"), ("q1", "p2")])

        # Non-finite cached value must be rejected.
        bad_cache = {k1: float("nan"), k2: -0.75}
        with self.assertRaises(ValueError):
            resolve_cache(pairs, queries, ocr_v1, bad_cache, meta)

        # bf16_parity_report: exact diffs and Spearman rank correlation with ties.
        ref = [1.0, 2.0, 2.0, 4.0]
        new = [1.02, 2.05, 1.95, 3.90]
        # ref average ranks: [1.0, 2.5, 2.5, 4.0]; new average ranks: [1.0, 3.0, 2.0, 4.0]
        # d^2 = 0 + 0.25 + 0.25 + 0 = 0.5; Pearson([1, 2.5, 2.5, 4], [1, 3, 2, 4]) = 4.5 / sqrt(4.5 * 5.0)
        expected_rho = 4.5 / (4.5 * 5.0) ** 0.5
        report = bf16_parity_report(ref, new)
        self.assertEqual(report["count"], 4)
        self.assertAlmostEqual(report["max_abs_diff"], 0.10, places=12)
        self.assertAlmostEqual(report["mean_abs_diff"], (0.02 + 0.05 + 0.05 + 0.10) / 4, places=12)
        self.assertAlmostEqual(report["spearman_r"], expected_rho, places=12)

        with self.assertRaises(ValueError):
            bf16_parity_report([], [])
        with self.assertRaises(ValueError):
            bf16_parity_report([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            bf16_parity_report([1.0, float("inf")], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
