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
from ablation_engine import (  # noqa: E402
    DEFAULT_CACHE_META,
    build_ablation_predictions,
    clustered_paired_bootstrap,
    connected_doc_clusters,
    evaluate_primary_non_inferiority,
    load_ec12_qwen_cache,
    open_and_score,
    replay_vidoseek_heldout,
    score_ranking,
    seal_predictions,
    select_symmetric_lambda,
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
        try:
            raw_scores_path = _find_input_path(".cache/m52-inputs/raw_scores.parquet")
            ocr_path = _find_input_path(
                "results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json"
            )
            vidoseek_path = _find_input_path("data/raw/vidoseek-e91a92b/vidoseek.json")
            bundle_dir = _find_input_path(
                "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle"
            )
        except FileNotFoundError as exc:
            self.skipTest(f"Local gitignored ViDoSeek raw input missing: {exc}")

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


class TestAblationEngine(unittest.TestCase):
    """Task 3: Sealed evaluation engine, historical replay parity, and clustered bootstrap."""

    def test_historical_vidoseek_test172_replay_matches_within_1e12(self) -> None:
        pred_gz = _find_input_path("results/lab/vidoseek/heldout/test_predictions.csv.gz")
        heldout_json = _find_input_path("results/lab/vidoseek/heldout/heldout_result.json")
        bundle_dir = _find_input_path(
            "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle"
        )
        qrels_path = bundle_dir / "qrels_test_sealed.json"

        replayed = replay_vidoseek_heldout(pred_gz, qrels_path)
        expected = json.loads(heldout_json.read_text(encoding="utf-8"))

        self.assertEqual(replayed["queries"], expected["queries"])
        expected_rows = ("static", "qarf", "qpaf", "f7_static_qwen4b", "f9_qpaf_qwen4b")
        for row in expected_rows:
            for metric in ("ndcg10", "recall1", "recall3"):
                self.assertLessEqual(
                    abs(replayed["mean"][row][metric] - expected["mean"][row][metric]),
                    1e-12,
                    msg=f"Mean mismatch on {row}.{metric}",
                )
            self.assertEqual(
                set(replayed["per_query"][row].keys()),
                set(expected["per_query"][row].keys()),
            )
            for qid, exp_q in expected["per_query"][row].items():
                got_q = replayed["per_query"][row][qid]
                for metric in ("ndcg10", "recall1", "recall3"):
                    self.assertLessEqual(
                        abs(got_q[metric] - exp_q[metric]),
                        1e-12,
                        msg=f"Per-query mismatch on {row}.{qid}.{metric}",
                    )

        # Verify symmetric lambda selection on committed ViDoSeek M2.8 OOF dev tables gives 0.8.
        f7 = json.loads(
            _find_input_path("results/lab/vidoseek/vidoseek-f7_qwen4b.json").read_text(
                encoding="utf-8"
            )
        )
        f9 = json.loads(
            _find_input_path("results/lab/vidoseek/vidoseek-f9_stack_qwen4b.json").read_text(
                encoding="utf-8"
            )
        )
        val_static = {float(l): float(v) for l, v in zip(f7["lambdas"], f7["mean_by_lambda"])}
        val_qpaf = {
            float(l): float(v) for l, v in zip(f9["lambdas"], f9["mean_by_lambda"]["qpaf"])
        }
        self.assertAlmostEqual(select_symmetric_lambda(val_static, val_qpaf), 0.8, places=12)

        # Ties on symmetric mean must select the smaller lambda.
        self.assertEqual(
            select_symmetric_lambda(
                {0.2: 0.70, 0.7: 0.85, 0.9: 0.75},
                {0.2: 0.70, 0.7: 0.75, 0.9: 0.85},
            ),
            0.7,
        )

        # Verify ec12 cache reconstruction if the sibling worktree cache is present.
        ec12_scores = Path(
            "C:/Users/lanph/.codex/worktrees/ec12/Artificial_Intelligent_Project/"
            "docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence/"
            "vidoseek-raw-scores/qwen-4b.json"
        )
        if ec12_scores.exists():
            ocr_path = _find_input_path(
                "results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json"
            )
            cache_map = load_ec12_qwen_cache(
                ec12_scores,
                pred_gz,
                bundle_dir / "splits/test_ids.txt",
                ocr_path,
                bundle_dir / "queries.json",
                DEFAULT_CACHE_META,
            )
            self.assertEqual(len(cache_map), 3440)
            self.assertTrue(all(isinstance(v, float) for v in cache_map.values()))

    def test_graded_ndcg_and_hit_match_vidore_formula(self) -> None:
        import math

        def benchmark_ref(ranked: list[str], gains: dict[str, int]) -> dict[str, float]:
            def dcg(values: list[int | float]) -> float:
                return sum(v / math.log2(i + 2) for i, v in enumerate(values[:10]))

            observed = [gains.get(pid, 0) for pid in ranked]
            ideal = dcg(sorted(gains.values(), reverse=True))
            return {
                "hit1": float(any(observed[:1])),
                "hit3": float(any(observed[:3])),
                "ndcg10": float(dcg(observed) / ideal) if ideal else 0.0,
            }

        ranked_q1 = ["p_g1", "p_x", "p_g2"] + [f"p_d{i}" for i in range(17)]
        qrels_q1 = {"p_g2": 2, "p_g1": 1}
        got_q1 = score_ranking(ranked_q1, qrels_q1, graded=True)
        ref_q1 = benchmark_ref(ranked_q1, qrels_q1)

        self.assertLessEqual(abs(got_q1["ndcg10"] - ref_q1["ndcg10"]), 1e-12)
        self.assertEqual(got_q1["hit1"], 1.0)
        self.assertEqual(got_q1["hit3"], 1.0)
        self.assertEqual(got_q1["hit20"], 1.0)
        self.assertAlmostEqual(got_q1["recall1"], 0.5, places=12)
        self.assertAlmostEqual(got_q1["recall3"], 1.0, places=12)
        self.assertAlmostEqual(got_q1["recall20"], 1.0, places=12)
        self.assertEqual(got_q1["relevant_in_top20"], 2)
        self.assertTrue(got_q1["has_positive"])

        # Binary mode ignores grade magnitude (treats both >= 1 as gain 1.0).
        got_q1_bin = score_ranking(ranked_q1, qrels_q1, graded=False)
        expected_bin_ndcg = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (
            1.0 / math.log2(2) + 1.0 / math.log2(3)
        )
        self.assertAlmostEqual(got_q1_bin["ndcg10"], expected_bin_ndcg, places=12)

        # Positive at rank 15 (0-indexed 14): outside top-10 (nDCG@10 = 0), inside top-20.
        ranked_q2 = [f"p_d{i}" for i in range(14)] + ["p_g2"] + [f"p_d{i}" for i in range(14, 19)]
        qrels_q2 = {"p_g2": 2}
        got_q2 = score_ranking(ranked_q2, qrels_q2, graded=True)
        self.assertEqual(got_q2["ndcg10"], 0.0)
        self.assertEqual(got_q2["hit1"], 0.0)
        self.assertEqual(got_q2["hit3"], 0.0)
        self.assertEqual(got_q2["hit20"], 1.0)
        self.assertEqual(got_q2["recall20"], 1.0)
        self.assertEqual(got_q2["relevant_in_top20"], 1)
        self.assertTrue(got_q2["has_positive"])

        # Zero-positive query returns 0.0 and has_positive=False, kept in denominator.
        got_q3 = score_ranking(ranked_q1, {}, graded=True)
        self.assertEqual(got_q3["ndcg10"], 0.0)
        self.assertEqual(got_q3["hit1"], 0.0)
        self.assertEqual(got_q3["hit20"], 0.0)
        self.assertEqual(got_q3["recall1"], 0.0)
        self.assertEqual(got_q3["relevant_in_top20"], 0)
        self.assertFalse(got_q3["has_positive"])
        mean_ndcg = (got_q1["ndcg10"] + got_q2["ndcg10"] + got_q3["ndcg10"]) / 3.0
        self.assertAlmostEqual(mean_ndcg, got_q1["ndcg10"] / 3.0, places=12)

        with self.assertRaises(ValueError):
            score_ranking(["p1", "p1"], {"p1": 1}, graded=True)

        # Offline sanity check against Dec 9 live-predictions.json if present on disk (no network).
        live_pred_path = Path(
            "C:/Users/lanph/.codex/worktrees/b8dd/Artificial_Intelligent_Project/"
            "docs/reports/tasks/qpaf-live-external-benchmark-20261209/evidence/live-predictions.json"
        )
        if live_pred_path.exists():
            live_pred = json.loads(live_pred_path.read_text(encoding="utf-8"))
            sample_rows = live_pred["requests"][:8]
            for row in sample_rows:
                ranked = row["ranked"]
                syn_qrels = {ranked[0]: 2, ranked[4]: 1}
                got = score_ranking(ranked, syn_qrels, graded=True)
                ref = benchmark_ref(ranked, syn_qrels)
                self.assertLessEqual(abs(got["ndcg10"] - ref["ndcg10"]), 1e-12)
                self.assertEqual(got["hit1"], ref["hit1"])
                self.assertEqual(got["hit3"], ref["hit3"])

    def test_connected_doc_clusters_and_cluster_bootstrap(self) -> None:
        qrels = {
            "q1": {"pA1": 1, "pB1": 2},
            "q2": {"pB2": 1},
            "q3": {"pC1": 1},
        }
        page_to_doc = {"pA1": "docA", "pB1": "docB", "pB2": "docB", "pC1": "docC"}
        clusters = connected_doc_clusters(["q1", "q2", "q3"], qrels, page_to_doc)
        self.assertEqual(clusters["q1"], clusters["q2"])
        self.assertNotEqual(clusters["q1"], clusters["q3"])
        self.assertEqual(len(set(clusters.values())), 2)

        # Exact query-weighted cluster bootstrap: cluster1 has 2 queries (sum +1.0), cluster2 has 1 (sum -0.5).
        a_by_q = {"q1": 1.0, "q2": 0.5, "q3": 0.0}
        b_by_q = {"q1": 0.5, "q2": 0.0, "q3": 0.5}
        boot_a = clustered_paired_bootstrap(a_by_q, b_by_q, clusters, draws=10_000, seed=20261209)
        boot_b = clustered_paired_bootstrap(a_by_q, b_by_q, clusters, draws=10_000, seed=20261209)
        self.assertEqual(boot_a, boot_b)
        self.assertEqual(boot_a["queries"], 3)
        self.assertEqual(boot_a["clusters"], 2)
        self.assertEqual(boot_a["wins"], 2)
        self.assertEqual(boot_a["ties"], 0)
        self.assertEqual(boot_a["losses"], 1)
        self.assertAlmostEqual(boot_a["delta"], 0.5 / 3.0, places=12)
        # Only possible resampled means are -0.5 (prob 0.25), +1/6 (prob 0.5), +0.5 (prob 0.25).
        self.assertAlmostEqual(boot_a["ci95"][0], -0.5, places=12)
        self.assertAlmostEqual(boot_a["ci95"][1], 0.5, places=12)

        # Zero-positive queries fall back to fallback_doc_by_query or unique __unmapped__:<qid>.
        clusters_zp = connected_doc_clusters(
            ["q1", "q2", "q3", "q4", "q5"],
            {**qrels, "q4": {}, "q5": {}},
            page_to_doc,
            fallback_doc_by_query={"q4": "docD"},
        )
        self.assertNotEqual(clusters_zp["q4"], clusters_zp["q5"])
        self.assertEqual(len(set(clusters_zp.values())), 4)

    def test_primary_non_inferiority_rule_checks_both_lower_bounds(self) -> None:
        pass_case = evaluate_primary_non_inferiority(
            {"ci95": [-0.0049, 0.01]}, {"ci95": [-0.0099, 0.02]}
        )
        self.assertTrue(pass_case["passed"])
        self.assertTrue(pass_case["ndcg10_pass"])
        self.assertTrue(pass_case["hit1_pass"])

        # Exact boundary equality must fail (strict > required).
        boundary_ndcg = evaluate_primary_non_inferiority(
            {"ci95": [-0.005, 0.01]}, {"ci95": [0.0, 0.02]}
        )
        self.assertFalse(boundary_ndcg["ndcg10_pass"])
        self.assertFalse(boundary_ndcg["passed"])

        boundary_hit1 = evaluate_primary_non_inferiority(
            {"ci95": [0.0, 0.01]}, {"ci95": [-0.01, 0.02]}
        )
        self.assertFalse(boundary_hit1["hit1_pass"])
        self.assertFalse(boundary_hit1["passed"])

        # CI containing 0 but lower bound below tolerance must fail.
        hit1_fail = evaluate_primary_non_inferiority(
            {"ci95": [-0.001, 0.02]}, {"ci95": [-0.015, 0.03]}
        )
        self.assertTrue(hit1_fail["ndcg10_pass"])
        self.assertFalse(hit1_fail["hit1_pass"])
        self.assertFalse(hit1_fail["passed"])

        ndcg_fail = evaluate_primary_non_inferiority(
            {"ci95": [-0.006, 0.02]}, {"ci95": [-0.002, 0.03]}
        )
        self.assertFalse(ndcg_fail["ndcg10_pass"])
        self.assertTrue(ndcg_fail["hit1_pass"])
        self.assertFalse(ndcg_fail["passed"])

    def _build_synthetic_ablation_fixture(self) -> tuple[dict, dict, dict, dict, dict]:
        pages = [f"p{i:02d}" for i in range(25)]
        query_ids = ["q1", "q2", "q3", "q4"]
        dataset_pack = {
            "dataset": "synthetic_ablation",
            "query_ids": query_ids,
            "page_ids_by_query": {q: list(pages) for q in query_ids},
        }
        gate_scores: dict[str, dict[str, dict[str, float]]] = {
            "static": {},
            "qpaf_sa": {},
            "qpaf_v1": {},
        }
        qwen_scores: dict[tuple[str, str], float] = {}

        for q_idx, qid in enumerate(query_ids):
            static_map = {p: 0.90 - 0.02 * i for i, p in enumerate(pages)}
            # QPAF-SA promotes p22 to #1 globally (0.99) and swaps p05 above p00 inside p00..p19.
            qpaf_sa_map = {p: 0.70 - 0.02 * i for i, p in enumerate(pages)}
            qpaf_sa_map["p22"] = 0.99
            qpaf_sa_map["p05"] = 0.85
            # QPAF-v1 promotes p23 to #1 globally.
            qpaf_v1_map = {p: 0.65 - 0.02 * i for i, p in enumerate(pages)}
            qpaf_v1_map["p23"] = 0.98

            gate_scores["static"][qid] = static_map
            gate_scores["qpaf_sa"][qid] = qpaf_sa_map
            gate_scores["qpaf_v1"][qid] = qpaf_v1_map

            for i, p in enumerate(pages):
                qwen_scores[(qid, p)] = float((i * 5 + q_idx) % 25) * 0.25 - 2.0
            # Make p05 and p22 strong under Qwen so Table A/B/C differences are distinct.
            qwen_scores[(qid, "p05")] = 4.0
            qwen_scores[(qid, "p22")] = 5.0

        qrels = {
            "q1": {"p05": 2, "p22": 1},
            "q2": {"p05": 1},
            "q3": {"p00": 2},
            "q4": {},  # zero-positive query kept in denominator
        }
        page_to_doc = {p: f"doc_{i // 5}" for i, p in enumerate(pages)}
        # Map p05 (idx 5 -> doc_1) and p22 (idx 22 -> doc_4) so q1 connects doc_1 and doc_4 with q2 (p05 -> doc_1).
        return dataset_pack, gate_scores, qwen_scores, qrels, page_to_doc

    def test_seal_and_open_reject_tamper_and_overwrite(self) -> None:
        dataset_pack, gate_scores, qwen_scores, qrels, page_to_doc = (
            self._build_synthetic_ablation_fixture()
        )
        predictions = build_ablation_predictions(
            dataset_pack, gate_scores, qwen_scores, shared_lambda=0.8
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policy_path = root / "frozen-policy.json"
            policy_path.write_text('{"shared_lambda": 0.8}\n', encoding="utf-8")
            pred_path = root / "predictions.json"
            seal_path = root / "predictions.seal.json"

            seal = seal_predictions(predictions, policy_path, pred_path, seal_path)
            self.assertFalse(seal["qrels_read"])

            # Re-sealing to an existing file must raise FileExistsError.
            with self.assertRaises(FileExistsError):
                seal_predictions(predictions, policy_path, pred_path, seal_path)

            # 1-byte tamper in predictions must raise ValueError and not create out_result.
            tampered_pred = root / "tampered_pred.json"
            raw_pred = pred_path.read_bytes()
            idx = raw_pred.rfind(b"p")
            flipped = bytes([raw_pred[idx] ^ 0x01])
            tampered_pred.write_bytes(raw_pred[:idx] + flipped + raw_pred[idx + 1 :])
            out_bad_pred = root / "bad_pred_result.json"
            with self.assertRaises(ValueError):
                open_and_score(
                    tampered_pred,
                    seal_path,
                    policy_path,
                    qrels,
                    page_to_doc,
                    out_bad_pred,
                    graded=True,
                    bootstrap_draws=200,
                )
            self.assertFalse(out_bad_pred.exists())

            # 1-byte tamper in policy must raise ValueError and not create out_result.
            tampered_policy = root / "tampered_policy.json"
            tampered_policy.write_bytes(b'{"shared_lambda": 0.9}\n')
            out_bad_policy = root / "bad_policy_result.json"
            with self.assertRaises(ValueError):
                open_and_score(
                    pred_path,
                    seal_path,
                    tampered_policy,
                    qrels,
                    page_to_doc,
                    out_bad_policy,
                    graded=True,
                    bootstrap_draws=200,
                )
            self.assertFalse(out_bad_policy.exists())

            # Valid open succeeds once and refuses overwriting on second call.
            out_ok = root / "results.json"
            res = open_and_score(
                pred_path,
                seal_path,
                policy_path,
                qrels,
                page_to_doc,
                out_ok,
                graded=True,
                bootstrap_draws=200,
            )
            self.assertTrue(out_ok.exists())
            self.assertEqual(res["queries"], 4)
            self.assertEqual(res["queries_without_positive"], 1)
            with self.assertRaises(FileExistsError):
                open_and_score(
                    pred_path,
                    seal_path,
                    policy_path,
                    qrels,
                    page_to_doc,
                    out_ok,
                    graded=True,
                    bootstrap_draws=200,
                )

    def test_matrix_isolation_shortlist_vs_prior(self) -> None:
        import numpy as np

        dataset_pack, gate_scores, qwen_scores, qrels, page_to_doc = (
            self._build_synthetic_ablation_fixture()
        )
        predictions = build_ablation_predictions(
            dataset_pack,
            gate_scores,
            qwen_scores,
            shared_lambda=0.8,
            extra_lambdas=(0.9,),
        )

        # Table A with S=static must NEVER contain p22 (which QPAF-SA promotes outside static top-20).
        table_a_static = predictions["table_a"]["static"]
        for arm in (
            "static|S",
            "qpaf_sa|S",
            "qpaf_v1|S",
            "static+qwen4b|S",
            "qpaf_sa+qwen4b|S",
            "qpaf_v1+qwen4b|S",
            "static+qwen4b@lam0.9|S",
            "qpaf_sa+qwen4b@lam0.9|S",
        ):
            self.assertIn(arm, table_a_static)
            for qid in dataset_pack["query_ids"]:
                ranked = table_a_static[arm][qid]
                self.assertEqual(len(ranked), 20)
                self.assertNotIn("p22", ranked)

        # Inside S=static, lam=0 qpaf_sa|S respects qpaf_sa's within-S order (p05 before p00).
        self.assertLess(
            table_a_static["qpaf_sa|S"]["q1"].index("p05"),
            table_a_static["qpaf_sa|S"]["q1"].index("p00"),
        )
        self.assertLess(
            table_a_static["static|S"]["q1"].index("p00"),
            table_a_static["static|S"]["q1"].index("p05"),
        )

        # Table B isolates shortlist quality: p22 is in qpaf_sa shortlist, absent from static shortlist.
        self.assertNotIn("p22", predictions["table_b"]["static"]["shortlist_pages"]["q1"])
        self.assertIn("p22", predictions["table_b"]["qpaf_sa"]["shortlist_pages"]["q1"])
        self.assertGreaterEqual(predictions["table_b"]["qpaf_sa"]["overlap"]["q1"]["diff_count"], 1)
        # Under fixed_static_prior on qpaf_sa shortlist, p22 is scored with static's base score inside S.
        S_qpaf = predictions["table_b"]["qpaf_sa"]["shortlist_pages"]["q1"]
        expected_fixed_static = [
            p
            for p, _ in score_in_shortlist(
                S_qpaf,
                gate_scores["static"]["q1"],
                {p: qwen_scores[("q1", p)] for p in S_qpaf},
                lam=0.8,
            )
        ]
        self.assertEqual(
            predictions["table_b"]["qpaf_sa"]["fixed_static_prior"]["q1"],
            expected_fixed_static,
        )

        # Table C uses natural full-pool F9 scoring: qpaf_sa+qwen4b matches score_full_pool on own top-20.
        pages = dataset_pack["page_ids_by_query"]["q1"]
        base_qpaf_arr = np.array([gate_scores["qpaf_sa"]["q1"][p] for p in pages], dtype=np.float64)
        own_top20 = top_k_pages(pages, base_qpaf_arr, k=20)
        expected_full = top_k_pages(
            pages,
            score_full_pool(
                pages,
                base_qpaf_arr,
                {p: qwen_scores[("q1", p)] for p in own_top20},
                lam=0.8,
                k=20,
            ),
            k=20,
        )
        self.assertEqual(predictions["table_c"]["qpaf_sa+qwen4b"]["q1"], expected_full)
        self.assertIn("p22", predictions["table_c"]["qpaf_sa+qwen4b"]["q1"])
        self.assertIn("qpaf_sa+qwen4b@lam0.9", predictions["table_c"])

        # End-to-end seal + open verifies Table A/B/C scoring and connected doc clusters.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            policy_path = root / "policy.json"
            policy_path.write_text('{"shared_lambda": 0.8}\n', encoding="utf-8")
            pred_path = root / "pred.json"
            seal_path = root / "seal.json"
            result_path = root / "res.json"
            seal_predictions(predictions, policy_path, pred_path, seal_path)
            res = open_and_score(
                pred_path,
                seal_path,
                policy_path,
                qrels,
                page_to_doc,
                result_path,
                graded=True,
                bootstrap_draws=200,
            )
            self.assertIn("primary_non_inferiority", res)
            self.assertEqual(res["clusters"], 3)  # {q1,q2} connected via doc_1, q3 in doc_0, q4 unmapped
            self.assertIn("static+qwen4b - qpaf_sa+qwen4b", res["table_a"]["static"]["comparisons"])
            self.assertIn("qpaf_sa_shortlist - static_shortlist", res["table_b"]["comparisons"]["pure_qwen"])
            self.assertIn("static+qwen4b - qpaf_sa+qwen4b", res["table_c"]["comparisons"])

    def test_cli_replay_seal_and_open_subcommands(self) -> None:
        import contextlib
        import io
        from ablation_engine import main as engine_main

        pred_gz = _find_input_path("results/lab/vidoseek/heldout/test_predictions.csv.gz")
        heldout_json = _find_input_path("results/lab/vidoseek/heldout/heldout_result.json")
        bundle_dir = _find_input_path(
            "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle"
        )
        qrels_path = bundle_dir / "qrels_test_sealed.json"
        f7_path = _find_input_path("results/lab/vidoseek/vidoseek-f7_qwen4b.json")
        f9_path = _find_input_path("results/lab/vidoseek/vidoseek-f9_stack_qwen4b.json")

        dataset_pack, gate_scores, qwen_scores, qrels, page_to_doc = (
            self._build_synthetic_ablation_fixture()
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            replay_out = root / "replay.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = engine_main(
                    [
                        "replay-historical",
                        "--predictions",
                        str(pred_gz),
                        "--qrels",
                        str(qrels_path),
                        "--expected-result",
                        str(heldout_json),
                        "--f7-dev",
                        str(f7_path),
                        "--f9-dev",
                        str(f9_path),
                        "--out",
                        str(replay_out),
                    ]
                )
            self.assertEqual(rc, 0)
            replay_data = json.loads(replay_out.read_text(encoding="utf-8"))
            self.assertLessEqual(replay_data["parity_max_abs_diff"], 1e-12)
            self.assertAlmostEqual(replay_data["lambda_transfer"], 0.8, places=12)

            # CLI seal -> CLI open workflow.
            pack_path = root / "pack.json"
            gates_path = root / "gates.json"
            qwen_path = root / "qwen.json"
            policy_path = root / "policy.json"
            qrels_file = root / "qrels.json"
            p2d_path = root / "page_to_doc.json"
            pred_path = root / "sealed_pred.json"
            seal_path = root / "sealed_pred.seal.json"
            res_path = root / "opened_res.json"

            pack_path.write_text(json.dumps(dataset_pack), encoding="utf-8")
            gates_path.write_text(json.dumps(gate_scores), encoding="utf-8")
            qwen_payload = {
                "pairs": [[q, p] for (q, p) in sorted(qwen_scores)],
                "scores": [qwen_scores[k] for k in sorted(qwen_scores)],
            }
            qwen_path.write_text(json.dumps(qwen_payload), encoding="utf-8")
            policy_path.write_text('{"lambda_transfer": 0.8}\n', encoding="utf-8")
            qrels_file.write_text(json.dumps(qrels), encoding="utf-8")
            p2d_path.write_text(json.dumps(page_to_doc), encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    engine_main(
                        [
                            "seal",
                            "--dataset-pack",
                            str(pack_path),
                            "--gate-scores",
                            str(gates_path),
                            "--qwen-scores",
                            str(qwen_path),
                            "--policy",
                            str(policy_path),
                            "--out-pred",
                            str(pred_path),
                            "--out-seal",
                            str(seal_path),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    engine_main(
                        [
                            "open",
                            "--predictions",
                            str(pred_path),
                            "--seal",
                            str(seal_path),
                            "--policy",
                            str(policy_path),
                            "--qrels",
                            str(qrels_file),
                            "--page-to-doc",
                            str(p2d_path),
                            "--graded",
                            "--draws",
                            "200",
                            "--out",
                            str(res_path),
                        ]
                    ),
                    0,
                )
            opened = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertEqual(opened["queries"], 4)
            self.assertEqual(opened["clusters"], 3)

            # CLI lock-policy workflow.
            full_gates_path = root / "full_gates.json"
            val_qrels_path = root / "val_qrels.json"
            locked_policy_path = root / "frozen_policy.json"
            full_gates = {
                "clean": {
                    "anchor": [0.0, 0.1, 0.9],
                    "state_dicts": {"qpaf_sa": {}, "qpaf_v1": {}},
                    "val_page_scores": gate_scores,
                },
                "transfer": {
                    "anchor": [0.0, 0.1, 0.9],
                    "state_dicts": {"qpaf_sa": {}, "qpaf_v1": {}},
                    "val_page_scores": gate_scores,
                },
            }
            full_gates_path.write_text(json.dumps(full_gates), encoding="utf-8")
            val_qrels_path.write_text(json.dumps(qrels), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    engine_main(
                        [
                            "lock-policy",
                            "--gates-json",
                            str(full_gates_path),
                            "--val-qrels",
                            str(val_qrels_path),
                            "--qwen-cache",
                            str(qwen_path),
                            "--f7-dev",
                            str(f7_path),
                            "--f9-dev",
                            str(f9_path),
                            "--out",
                            str(locked_policy_path),
                        ]
                    ),
                    0,
                )
            locked = json.loads(locked_policy_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(locked["lambda_transfer"], 0.8, places=12)
            self.assertIn("lambda_clean", locked)
            self.assertFalse(locked["qrels_test_read"])

            # CLI build-pairs workflow using real OCR & ec12 cache when available.
            ec12_scores = Path(
                "C:/Users/lanph/.codex/worktrees/ec12/Artificial_Intelligent_Project/"
                "docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence/"
                "vidoseek-raw-scores/qwen-4b.json"
            )
            if ec12_scores.exists():
                ocr_path = _find_input_path(
                    "results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json"
                )
                first_qid = (bundle_dir / "splits/test_ids.txt").read_text(
                    encoding="utf-8"
                ).split()[0]
                import gzip
                import csv

                sample_pages: list[str] = []
                with gzip.open(pred_gz, "rt", encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row["query_id"] == first_qid:
                            sample_pages.append(row["page_id"])
                mini_gates = {
                    "transfer": {
                        "test_page_scores": {
                            "static": {first_qid: {p: 1.0 - 0.001 * i for i, p in enumerate(sample_pages)}},
                            "qpaf_sa": {first_qid: {p: 0.9 - 0.001 * i for i, p in enumerate(sample_pages)}},
                        }
                    }
                }
                mini_gates_path = root / "mini_gates.json"
                out_pairs = root / "missing_pairs.json"
                out_parity = root / "parity_pairs.json"
                out_manifest = root / "pairs_manifest.json"
                mini_gates_path.write_text(json.dumps(mini_gates), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        engine_main(
                            [
                                "build-pairs",
                                "--gates-json",
                                str(mini_gates_path),
                                "--queries",
                                str(bundle_dir / "queries.json"),
                                "--ocr",
                                str(ocr_path),
                                "--ec12-scores",
                                str(ec12_scores),
                                "--test-predictions-gz",
                                str(pred_gz),
                                "--test-ids",
                                str(bundle_dir / "splits/test_ids.txt"),
                                "--out-pairs",
                                str(out_pairs),
                                "--out-parity-pairs",
                                str(out_parity),
                                "--out-manifest",
                                str(out_manifest),
                            ]
                        ),
                        0,
                    )
                manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
                self.assertGreaterEqual(manifest["union_pair_count"], 20)
                self.assertEqual(
                    manifest["cache_hits"] + manifest["cache_misses"],
                    manifest["union_pair_count"],
                )
                self.assertGreaterEqual(manifest["cache_hits"], 1)

    def test_cli_build_pairs_and_seal_support_dict_ocr_and_optional_sha(self) -> None:
        import contextlib
        import io
        from ablation_engine import main as engine_main

        dataset_pack, gate_scores, qwen_scores, qrels, page_to_doc = (
            self._build_synthetic_ablation_fixture()
        )
        queries = {qid: f"Question for {qid}" for qid in dataset_pack["query_ids"]}
        pages = dataset_pack["page_ids_by_query"]["q1"]
        dict_ocr = {pid: f"ViDoRe V3 page text for {pid}" for pid in pages}

        full_cache = {
            cache_pair_key(
                DEFAULT_CACHE_META["model"],
                DEFAULT_CACHE_META["revision"],
                DEFAULT_CACHE_META["prompt_sha256"],
                DEFAULT_CACHE_META["max_length"],
                queries[qid],
                pid,
                dict_ocr[pid],
            ): score
            for (qid, pid), score in qwen_scores.items()
        }
        # Leave out q1/p00 from partial_cache so build-pairs sees both cache hits and misses.
        partial_cache = dict(full_cache)
        dropped_key = cache_pair_key(
            DEFAULT_CACHE_META["model"],
            DEFAULT_CACHE_META["revision"],
            DEFAULT_CACHE_META["prompt_sha256"],
            DEFAULT_CACHE_META["max_length"],
            queries["q1"],
            "p00",
            dict_ocr["p00"],
        )
        partial_cache.pop(dropped_key)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ocr_path = root / "vidore_ocr.json"
            ocr_bytes = (json.dumps(dict_ocr, sort_keys=True) + "\n").encode("utf-8")
            ocr_path.write_bytes(ocr_bytes)
            actual_ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

            queries_path = root / "queries.json"
            queries_path.write_text(json.dumps(queries), encoding="utf-8")
            pack_path = root / "pack.json"
            pack_path.write_text(json.dumps(dataset_pack), encoding="utf-8")
            gates_path = root / "gates.json"
            gates_path.write_text(json.dumps(gate_scores), encoding="utf-8")
            wrapped_gates_path = root / "wrapped_gates.json"
            wrapped_gates_path.write_text(
                json.dumps({"transfer": {"page_scores": gate_scores}}), encoding="utf-8"
            )
            partial_cache_path = root / "partial_cache.json"
            partial_cache_path.write_text(json.dumps(partial_cache), encoding="utf-8")
            full_cache_path = root / "full_cache.json"
            full_cache_path.write_text(json.dumps(full_cache), encoding="utf-8")
            policy_path = root / "policy.json"
            policy_path.write_text('{"lambda_transfer": 0.8}\n', encoding="utf-8")

            # 1. build-pairs works on {page_id: text} OCR without --ec12-scores and records actual ocr_sha256.
            out_pairs = root / "missing_pairs.json"
            out_manifest = root / "manifest.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = engine_main(
                    [
                        "build-pairs",
                        "--gates-json",
                        str(wrapped_gates_path),
                        "--queries",
                        str(queries_path),
                        "--ocr",
                        str(ocr_path),
                        "--existing-cache",
                        str(partial_cache_path),
                        "--out-pairs",
                        str(out_pairs),
                        "--out-manifest",
                        str(out_manifest),
                    ]
                )
            self.assertEqual(rc, 0)
            manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest["ocr_sha256"], actual_ocr_sha)
            self.assertEqual(manifest["cache_misses"], 1)
            self.assertEqual(manifest["cache_hits"], manifest["union_pair_count"] - 1)
            self.assertEqual(json.loads(out_pairs.read_text(encoding="utf-8"))["pairs"], [["q1", "p00"]])

            # 2. --expected-ocr-sha256 accepts matching SHA and rejects mismatched SHA on build-pairs & seal.
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ok = engine_main(
                    [
                        "build-pairs",
                        "--gates-json",
                        str(wrapped_gates_path),
                        "--queries",
                        str(queries_path),
                        "--ocr",
                        str(ocr_path),
                        "--expected-ocr-sha256",
                        actual_ocr_sha,
                        "--existing-cache",
                        str(partial_cache_path),
                        "--out-pairs",
                        str(out_pairs),
                        "--out-manifest",
                        str(out_manifest),
                    ]
                )
            self.assertEqual(rc_ok, 0)

            with self.assertRaises(ValueError):
                engine_main(
                    [
                        "build-pairs",
                        "--gates-json",
                        str(wrapped_gates_path),
                        "--queries",
                        str(queries_path),
                        "--ocr",
                        str(ocr_path),
                        "--expected-ocr-sha256",
                        "0" * 64,
                        "--out-pairs",
                        str(out_pairs),
                        "--out-manifest",
                        str(out_manifest),
                    ]
                )

            pred_path = root / "pred.json"
            seal_path = root / "pred.seal.json"
            with self.assertRaises(ValueError):
                engine_main(
                    [
                        "seal",
                        "--dataset-pack",
                        str(pack_path),
                        "--gate-scores",
                        str(gates_path),
                        "--qwen-scores",
                        str(full_cache_path),
                        "--policy",
                        str(policy_path),
                        "--queries",
                        str(queries_path),
                        "--ocr",
                        str(ocr_path),
                        "--expected-ocr-sha256",
                        "0" * 64,
                        "--out-pred",
                        str(pred_path),
                        "--out-seal",
                        str(seal_path),
                    ]
                )

            # 3. seal succeeds with custom {page_id: text} OCR + cache-key Qwen JSON (and optional matching SHA).
            with contextlib.redirect_stdout(io.StringIO()):
                rc_seal = engine_main(
                    [
                        "seal",
                        "--dataset-pack",
                        str(pack_path),
                        "--gate-scores",
                        str(gates_path),
                        "--qwen-scores",
                        str(full_cache_path),
                        "--policy",
                        str(policy_path),
                        "--queries",
                        str(queries_path),
                        "--ocr",
                        str(ocr_path),
                        "--out-pred",
                        str(pred_path),
                        "--out-seal",
                        str(seal_path),
                    ]
                )
            self.assertEqual(rc_seal, 0)
            self.assertTrue(pred_path.exists())
            self.assertTrue(seal_path.exists())

            # 4. open scores the sealed predictions cleanly.
            qrels_path = root / "qrels.json"
            p2d_path = root / "page_to_doc.json"
            res_path = root / "result.json"
            qrels_path.write_text(json.dumps(qrels), encoding="utf-8")
            p2d_path.write_text(json.dumps(page_to_doc), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_open = engine_main(
                    [
                        "open",
                        "--predictions",
                        str(pred_path),
                        "--seal",
                        str(seal_path),
                        "--policy",
                        str(policy_path),
                        "--qrels",
                        str(qrels_path),
                        "--page-to-doc",
                        str(p2d_path),
                        "--graded",
                        "--draws",
                        "200",
                        "--out",
                        str(res_path),
                    ]
                )
            self.assertEqual(rc_open, 0)
            self.assertEqual(json.loads(res_path.read_text(encoding="utf-8"))["queries"], 4)


def _make_modal_stub(*, is_local: bool):
    """Build a minimal `modal` module stub for offline unit tests."""
    import types

    stub = types.ModuleType("modal")
    stub.is_local = lambda: is_local

    class _StubImage:
        def pip_install_from_requirements(self, *_args, **_kwargs):
            return self

        def pip_install(self, *_args, **_kwargs):
            return self

        def env(self, *_args, **_kwargs):
            return self

        def add_local_dir(self, *_args, **_kwargs):
            return self

        def add_local_file(self, *_args, **_kwargs):
            return self

    class _StubImageNamespace:
        @staticmethod
        def debian_slim(**_kwargs):
            return _StubImage()

    class _StubVolume:
        def __init__(self, name: str):
            self.name = name

        @classmethod
        def from_name(cls, name: str, **_kwargs):
            return cls(name)

        def with_mount_options(self, **_kwargs):
            raise AssertionError("Volume must remain writable (do not use read_only=True)")

    class _StubApp:
        def __init__(self, name: str):
            self.name = name
            self.app_id = "ap-stub"
            self.functions = {}

        def function(self, **kwargs):
            def _decorator(fn):
                self.functions[fn.__name__] = kwargs
                return fn

            return _decorator

        def local_entrypoint(self):
            def _decorator(fn):
                return fn

            return _decorator

    stub.Image = _StubImageNamespace
    stub.Volume = _StubVolume
    stub.App = _StubApp
    return stub


def _import_worker_with_stub(module_name: str, *, is_local: bool = False):
    """Import an evidence Modal worker module with a stub `modal` module."""
    import importlib
    from unittest.mock import patch

    sys.modules.pop(module_name, None)
    with patch.dict(sys.modules, {"modal": _make_modal_stub(is_local=is_local)}):
        return importlib.import_module(module_name)


class TestWorkersAndBudget(unittest.TestCase):
    """Task 4: Budget guard, label-leak refusal, shard merging, and isolated /root/ Modal imports."""

    def test_budget_guard_tracks_spend_and_blocks_overrun(self) -> None:
        from budget_guard import (
            BudgetExceededError,
            DEFAULT_CAP_USD,
            L4_USD_PER_SECOND,
            check_can_spend,
            load_ledger,
            record_spend,
        )

        self.assertAlmostEqual(L4_USD_PER_SECOND, 0.000206, places=12)
        self.assertAlmostEqual(DEFAULT_CAP_USD, 5.0, places=12)

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "budget-ledger.json"

            empty = load_ledger(ledger_path)
            self.assertEqual(empty["total_usd"], 0.0)
            self.assertEqual(empty["remaining_usd"], 5.0)
            self.assertEqual(empty["entries"], [])

            gpu_s = 2.10 / L4_USD_PER_SECOND
            updated = record_spend(
                ledger_path,
                "stage1:hr",
                gpu_s,
                metadata={"domain": "vidore/vidore_v3_hr"},
            )
            self.assertTrue(ledger_path.is_file())
            self.assertAlmostEqual(updated["total_usd"], 2.10, places=12)
            self.assertAlmostEqual(updated["remaining_usd"], 2.90, places=12)

            reloaded = load_ledger(ledger_path)
            self.assertAlmostEqual(reloaded["total_usd"], 2.10, places=12)
            self.assertEqual(len(reloaded["entries"]), 1)

            allowed = check_can_spend(ledger_path, 2.50)
            self.assertTrue(allowed["allowed"])
            self.assertAlmostEqual(allowed["projected_total_usd"], 4.60, places=12)

            with self.assertRaises(BudgetExceededError):
                check_can_spend(ledger_path, 3.00)

            with self.assertRaises(ValueError):
                check_can_spend(ledger_path, -0.01)
            with self.assertRaises(ValueError):
                record_spend(ledger_path, "bad", float("nan"))

    def test_trainer_rejects_test_query_ids_in_qrels(self) -> None:
        trainer_mod = _import_worker_with_stub("modal_train_gates", is_local=False)
        assert_no_test_label_leak = trainer_mod.assert_no_test_label_leak

        qrels_train = {"q_tr_1": {"p1": 1}, "q_tr_2": {"p2": 1}}
        qrels_val = {"q_val_1": {"p3": 1}}
        forbidden_test = {"q_test_1", "q_test_2"}

        assert_no_test_label_leak(qrels_train, qrels_val, forbidden_test)

        with self.assertRaises(ValueError):
            assert_no_test_label_leak(
                {**qrels_train, "q_test_1": {"p9": 1}},
                qrels_val,
                forbidden_test,
            )

        with self.assertRaises(ValueError):
            assert_no_test_label_leak(
                qrels_train,
                {**qrels_val, "q_test_2": {"p8": 1}},
                forbidden_test,
            )

    def test_qwen_shard_merge_rejects_duplicates_missing_and_nonfinite(self) -> None:
        qwen_mod = _import_worker_with_stub("modal_qwen_score", is_local=False)
        merge_qwen_shards = qwen_mod.merge_qwen_shards

        self.assertEqual(qwen_mod.PROMPT_SHA256, DEFAULT_CACHE_META["prompt_sha256"])

        expected_pairs = [["q1", "p1"], ["q1", "p2"], ["q2", "p1"], ["q2", "p3"]]
        shard_0 = {
            "pairs": [["q1", "p1"], ["q2", "p1"]],
            "scores": [1.5, -0.25],
            "gpu_seconds": 12.5,
            "gpu": "NVIDIA L4",
        }
        shard_1 = {
            "pairs": [["q1", "p2"], ["q2", "p3"]],
            "scores": [0.75, 3.0],
            "gpu_seconds": 17.5,
            "gpu": "NVIDIA L4",
        }

        merged = merge_qwen_shards([shard_1, shard_0], expected_pairs)
        self.assertEqual(merged["pairs"], expected_pairs)
        self.assertEqual(merged["scores"], [1.5, 0.75, -0.25, 3.0])
        self.assertAlmostEqual(merged["gpu_seconds"], 30.0, places=12)

        # Duplicate pair across shards must be rejected.
        with self.assertRaises(ValueError):
            merge_qwen_shards(
                [
                    shard_0,
                    {
                        "pairs": [["q1", "p1"], ["q1", "p2"], ["q2", "p3"]],
                        "scores": [1.5, 0.75, 3.0],
                        "gpu_seconds": 5.0,
                    },
                ],
                expected_pairs,
            )

        # Missing pair must be rejected.
        with self.assertRaises(ValueError):
            merge_qwen_shards(
                [
                    shard_0,
                    {"pairs": [["q1", "p2"]], "scores": [0.75], "gpu_seconds": 5.0},
                ],
                expected_pairs,
            )

        # Non-finite (NaN / Inf) scores must be rejected.
        for bad_score in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                merge_qwen_shards(
                    [
                        shard_0,
                        {
                            "pairs": [["q1", "p2"], ["q2", "p3"]],
                            "scores": [bad_score, 3.0],
                            "gpu_seconds": 5.0,
                        },
                    ],
                    expected_pairs,
                )

    def test_stage1_check_rejects_wrong_counts(self) -> None:
        stage1_mod = _import_worker_with_stub("modal_vidore_stage1", is_local=False)
        merge_stage1_check = stage1_mod.merge_stage1_check

        valid_manifest = {
            "domain": "vidore/vidore_v3_hr",
            "page_count": 1110,
            "query_count": 318,
            "doc_count": 16,
            "gpu_seconds": 95.4,
        }
        merge_stage1_check(valid_manifest, expected_pages=1110, expected_queries=318)

        with self.assertRaises(ValueError):
            merge_stage1_check(valid_manifest, expected_pages=1109, expected_queries=318)
        with self.assertRaises(ValueError):
            merge_stage1_check(valid_manifest, expected_pages=1110, expected_queries=317)
        with self.assertRaises(ValueError):
            merge_stage1_check(
                {**valid_manifest, "gpu_seconds": -1.0},
                expected_pages=1110,
                expected_queries=318,
            )

        bm25 = stage1_mod.BM25Index(["revenue margin table", "chart layout"])
        scores = bm25.search("margin")
        self.assertGreater(float(scores[0]), float(scores[1]))
        self.assertEqual(float(scores[1]), 0.0)

    def test_modal_workers_import_cleanly_at_root_path_without_local_repo(self) -> None:
        import importlib.util
        import shutil
        from unittest.mock import patch

        worker_names = (
            "modal_train_gates",
            "modal_vidore_stage1",
            "modal_qwen_score",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            isolated_dir = Path(tmpdir)
            for name in worker_names:
                src = EVIDENCE_DIR / f"{name}.py"
                dst = isolated_dir / f"{name}.py"
                shutil.copy2(src, dst)

            stub = _make_modal_stub(is_local=False)
            cleaned_path = [
                p for p in sys.path if Path(p or ".").resolve() != EVIDENCE_DIR.resolve()
            ]
            for name in worker_names:
                dst = isolated_dir / f"{name}.py"
                mod_key = f"_isolated_root_{name}"
                spec = importlib.util.spec_from_file_location(mod_key, dst)
                self.assertIsNotNone(spec)
                module = importlib.util.module_from_spec(spec)
                with (
                    patch.dict(sys.modules, {"modal": stub}),
                    patch.object(sys, "path", [str(isolated_dir), *cleaned_path]),
                ):
                    spec.loader.exec_module(module)
                self.assertTrue(hasattr(module, "app"))
                for fn_cfg in module.app.functions.values():
                    self.assertEqual(fn_cfg.get("timeout"), 1800)
                    self.assertEqual(fn_cfg.get("retries"), 0)
                    if "gpu" in fn_cfg:
                        self.assertEqual(fn_cfg.get("gpu"), "L4")
                        self.assertEqual(fn_cfg.get("max_containers"), 4)
                        self.assertIn("/jev", fn_cfg.get("volumes", {}))

    def test_worker_entrypoints_enforce_budget_and_write_calls_journal(self) -> None:
        import contextlib
        import io
        from unittest.mock import patch
        from budget_guard import BudgetExceededError, L4_USD_PER_SECOND, load_ledger

        trainer_mod = _import_worker_with_stub("modal_train_gates", is_local=False)
        stage1_mod = _import_worker_with_stub("modal_vidore_stage1", is_local=False)
        qwen_mod = _import_worker_with_stub("modal_qwen_score", is_local=False)

        class _DummyCall:
            def __init__(self, obj_id: str, payload: bytes):
                self.object_id = obj_id
                self._payload = payload

            def get(self, timeout: int = 1800) -> bytes:
                return self._payload

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ledger_path = root / "budget-ledger.json"

            # 1. modal_train_gates.main rejects wrong raw_scores SHA-256 before spawning.
            bad_raw = root / "raw_scores.parquet"
            bad_raw.write_bytes(b"wrong")
            ckpt = root / "best.pt"
            ckpt.write_bytes(b"wrong-ckpt")
            bundle = root / "bundle"
            (bundle / "splits").mkdir(parents=True)
            for fname in ("train_ids.txt", "val_ids.txt", "test_ids.txt"):
                (bundle / "splits" / fname).write_text("q1\n", encoding="utf-8")
            (bundle / "queries.json").write_text('{"q1": "q"}\n', encoding="utf-8")
            (bundle / "qrels_development.json").write_text('{"q1": {"p1": 1}}\n', encoding="utf-8")
            clean_dir = root / "clean"
            clean_dir.mkdir()
            (clean_dir / "splits_clean.json").write_text(
                json.dumps({"splits": {"train_clean": ["q1"], "val_clean": [], "test_clean": ["q2"]}}),
                encoding="utf-8",
            )
            (clean_dir / "qrels_train_clean.json").write_text('{"q1": {"p1": 1}}\n', encoding="utf-8")
            (clean_dir / "qrels_val_clean.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                trainer_mod.main(
                    str(bad_raw),
                    str(bundle),
                    str(clean_dir),
                    str(ckpt),
                    str(root / "gates.json"),
                )

            # 2. modal_vidore_stage1.main checks budget, handles visual_shards=2, writes calls + ledger.
            policy_path = root / "policy.json"
            policy_path.write_text('{"transfer": {"anchor": [0.0, 0.1, 0.9]}}\n', encoding="utf-8")
            qpack_path = root / "queries.json"
            qpack_path.write_text(
                json.dumps(
                    {
                        "dataset": "vidore/vidore_v3_industrial",
                        "revision": "rev123",
                        "queries": [["q1", "First question?"], ["q2", "Second question?"]],
                    }
                ),
                encoding="utf-8",
            )
            summary_path = root / "stage1-summary.json"
            cache_dir = root / "stage1-cache"

            with self.assertRaises(BudgetExceededError):
                stage1_mod.main(
                    "vidore/vidore_v3_industrial",
                    "rev123",
                    str(policy_path),
                    str(qpack_path),
                    str(summary_path),
                    str(cache_dir),
                    str(ledger_path),
                    visual_shards=2,
                    projected_usd=5.50,
                )

            vis_calls = []

            def _fake_vis_spawn(domain, revision, shard_idx, num_shards):
                vis_calls.append((domain, revision, shard_idx, num_shards))
                payload = json.dumps(
                    {
                        "shard_index": shard_idx,
                        "num_shards": num_shards,
                        "gpu_seconds": 100.0 + shard_idx,
                    }
                ).encode("utf-8")
                return _DummyCall(f"fc-vis-{shard_idx}", payload)

            def _fake_stage1_spawn(domain, revision, policy_bytes, query_rows, visual_shards):
                payload = json.dumps(
                    {
                        "manifest": {
                            "domain": domain,
                            "revision": revision,
                            "page_count": 5244,
                            "query_count": len(query_rows),
                            "doc_count": 28,
                            "union_pair_count": 2,
                            "union_pairs_path": "/jev/controlled-ablation-20261209/vidore_v3_industrial/union_pairs.json.gz",
                            "gpu_seconds": 50.0,
                        },
                        "dataset_pack": {
                            "dataset": domain,
                            "query_ids": [r[0] for r in query_rows],
                            "page_ids_by_query": {r[0]: ["p1", "p2"] for r in query_rows},
                        },
                        "gate_scores": {
                            "static": {r[0]: {"p1": 0.9, "p2": 0.1} for r in query_rows},
                            "qpaf_sa": {r[0]: {"p1": 0.8, "p2": 0.2} for r in query_rows},
                        },
                        "page_to_doc": {f"p{i}": f"doc_{i % 28}" for i in range(5244)},
                        "union_pairs": [["q1", "p1"], ["q2", "p2"]],
                        "gpu_seconds": 50.0,
                    }
                ).encode("utf-8")
                return _DummyCall("fc-stage1", payload)

            with (
                patch.object(stage1_mod.encode_visual_shard, "spawn", side_effect=_fake_vis_spawn, create=True),
                patch.object(stage1_mod.run_domain_stage1, "spawn", side_effect=_fake_stage1_spawn, create=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                stage1_mod.main(
                    "vidore/vidore_v3_industrial",
                    "rev123",
                    str(policy_path),
                    str(qpack_path),
                    str(summary_path),
                    str(cache_dir),
                    str(ledger_path),
                    visual_shards=2,
                    projected_usd=0.45,
                )

            self.assertEqual(len(vis_calls), 2)
            self.assertTrue(summary_path.is_file())
            self.assertTrue(summary_path.with_suffix(".calls.json").is_file())
            self.assertTrue((cache_dir / "gate_scores.json").is_file())
            ledger_after_s1 = load_ledger(ledger_path)
            self.assertAlmostEqual(ledger_after_s1["total_gpu_seconds"], 251.0, places=12)

            # 3. modal_qwen_score.main checks budget, spawns shards, merges, records spend.
            pairs_path = root / "pairs.json"
            pairs_path.write_text(
                json.dumps(
                    {
                        "queries": {"q1": "Q1?", "q2": "Q2?"},
                        "pages": {"p1": "Doc 1", "p2": "Doc 2"},
                        "pairs": [["q1", "p1"], ["q2", "p2"]],
                    }
                ),
                encoding="utf-8",
            )
            qwen_out = root / "qwen_out.json"
            with self.assertRaises(BudgetExceededError):
                qwen_mod.main(
                    "test-run",
                    str(pairs_path),
                    str(qwen_out),
                    str(ledger_path),
                    num_shards=2,
                    projected_usd=5.0,
                )

            def _fake_qwen_spawn(shard_id, run_tag, payload_bytes, volume_pairs_path=""):
                req = json.loads(payload_bytes.decode("utf-8"))
                payload = json.dumps(
                    {
                        "shard_id": shard_id,
                        "run_tag": run_tag,
                        "pairs": req["pairs"],
                        "scores": [1.0 + shard_id for _ in req["pairs"]],
                        "cache_keys": [f"ck_{shard_id}_{i}" for i in range(len(req["pairs"]))],
                        "gpu_seconds": 10.0 + shard_id,
                        "gpu": "NVIDIA L4",
                    }
                ).encode("utf-8")
                return _DummyCall(f"fc-qwen-{shard_id}", payload)

            with (
                patch.object(qwen_mod.score_qwen_shard, "spawn", side_effect=_fake_qwen_spawn, create=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                qwen_mod.main(
                    "test-run",
                    str(pairs_path),
                    str(qwen_out),
                    str(ledger_path),
                    num_shards=4,
                    projected_usd=0.25,
                )

            merged = json.loads(qwen_out.read_text(encoding="utf-8"))
            self.assertEqual(merged["pairs"], [["q1", "p1"], ["q2", "p2"]])
            self.assertEqual(merged["scores"], [1.0, 2.0])
            self.assertAlmostEqual(merged["gpu_seconds"], 21.0, places=12)
            self.assertTrue(qwen_out.with_suffix(".calls.json").is_file())
            self.assertTrue(qwen_out.with_suffix(".cache.json").is_file())
            ledger_final = load_ledger(ledger_path)
            self.assertAlmostEqual(ledger_final["total_gpu_seconds"], 272.0, places=12)
            self.assertAlmostEqual(
                ledger_final["total_usd"], 272.0 * L4_USD_PER_SECOND, places=12
            )


class TestVerifyBundleHelpers(unittest.TestCase):
    """Fresh-clone portability checks for verify_bundle helpers."""

    def test_unittest_ok_regex_accepts_skipped_and_rejects_failed(self) -> None:
        from verify_bundle import UNITTEST_OK_RE

        self.assertIsNotNone(UNITTEST_OK_RE.search("Ran 22 tests in 1.23s\n\nOK\n"))
        self.assertIsNotNone(
            UNITTEST_OK_RE.search("Ran 22 tests in 1.23s\n\nOK (skipped=1)\n")
        )
        self.assertIsNone(
            UNITTEST_OK_RE.search("Ran 22 tests in 1.23s\n\nFAILED (failures=1)\n")
        )
        self.assertIsNone(
            UNITTEST_OK_RE.search("Ran 22 tests in 1.23s\n\nFAILED (errors=1)\n")
        )


if __name__ == "__main__":
    unittest.main()
