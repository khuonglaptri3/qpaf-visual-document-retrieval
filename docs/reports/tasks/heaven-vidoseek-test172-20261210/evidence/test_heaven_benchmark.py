"""TDD unit-test suite for Mục 5 HEAVEN vs F9 vs static+Qwen4B on ViDoSeek TEST-172."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "src" / "qpaf").is_dir() and (
            candidate / "scripts" / "external_test172.py"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


EVIDENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = _find_repo_root(EVIDENCE_DIR)
for _path in (str(EVIDENCE_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import external_test172  # noqa: E402
from qpaf.m28.expansion import build_expanded_candidates, document_ids  # noqa: E402

import heaven_common as hc  # noqa: E402


PAGE_HASHES_CSV = (
    REPO_ROOT
    / "results"
    / "m2.6"
    / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
    / "output"
    / "page_hashes.csv"
)


def _l2_norm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    return arr / norms


def _naive_heaven_reference_no_l2(
    *,
    q_dse: np.ndarray,
    vs_page_emb: np.ndarray,
    page_emb: np.ndarray,
    page_to_chunk_indices: list[list[int]],
    q_key: np.ndarray,
    q_non_key: np.ndarray,
    image_emb: np.ndarray,
    page_ids: list[str],
    alpha: float = 0.1,
    filter_ratio_stage1: float = 0.5,
    k: int = 200,
    filter_ratio_stage2: float = 0.25,
    beta: float = 0.3,
) -> np.ndarray:
    """Deliberately omits the three full-corpus L2 normalizations for divergence testing."""
    n_pages = len(page_ids)
    page_names = np.asarray(page_ids)
    vs_scores = vs_page_emb @ q_dse
    page_vs = np.array([vs_scores[idx].max() for idx in page_to_chunk_indices], dtype=np.float64)
    page_scores = page_emb @ q_dse
    topk_s1 = min(int(filter_ratio_stage1 * n_pages), n_pages)
    keep_s1 = np.lexsort((page_names, -page_vs))[:topk_s1]
    mask_s1 = np.zeros(n_pages, dtype=np.float64)
    mask_s1[keep_s1] = 1.0
    score_stage1 = alpha * page_vs + (1.0 - alpha) * (page_scores * mask_s1)

    k_eff = min(k, n_pages)
    top_k_idx = np.lexsort((page_names, -score_stage1))[:k_eff]
    key_mask = np.zeros(n_pages, dtype=bool)
    key_mask[top_k_idx] = True

    score_key = (
        (image_emb @ q_key.T).max(axis=1).sum(axis=1)
        if q_key.shape[0] > 0
        else np.zeros(n_pages, dtype=np.float64)
    )
    score_key_masked = np.where(key_mask, score_key, 0.0)

    k_refine = min(int(k * filter_ratio_stage2), k_eff)
    key_idx = np.flatnonzero(key_mask)
    sub_order = np.lexsort((page_names[key_idx], -score_key_masked[key_idx]))[:k_refine]
    non_key_mask = np.zeros(n_pages, dtype=bool)
    non_key_mask[key_idx[sub_order]] = True

    score_non_key = (
        (image_emb @ q_non_key.T).max(axis=1).sum(axis=1)
        if q_non_key.shape[0] > 0
        else np.zeros(n_pages, dtype=np.float64)
    )
    score_non_key_masked = np.where(non_key_mask, score_non_key, 0.0)
    return beta * score_stage1 + (1.0 - beta) * (score_key_masked + score_non_key_masked)


class TestHeavenCommon(unittest.TestCase):
    def test_select_pilot_documents_deterministic_and_page_mapping_roundtrip(self) -> None:
        raw_bytes = PAGE_HASHES_CSV.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw_bytes).hexdigest(),
            hc.FROZEN_INPUT_SHA256["page_hashes.csv"],
        )
        rows = [
            {
                "page_id": row["page_id"],
                "document_id": row["document_id"],
                "page_number": int(row["page_number"]),
            }
            for row in csv.DictReader(raw_bytes.decode("utf-8-sig").splitlines())
        ]
        self.assertEqual(len(rows), hc.PAGE_COUNT)

        # Deterministic 5-document label-free pilot selection across the 4 buckets.
        pilot_a = hc.select_pilot_documents(rows)
        pilot_b = hc.select_pilot_documents(list(reversed(rows)))
        self.assertEqual(pilot_a, pilot_b)
        self.assertEqual(len(pilot_a["document_ids"]), 5)
        self.assertEqual(len(set(pilot_a["document_ids"])), 5)

        doc_counts: dict[str, int] = {}
        for row in rows:
            doc_counts[row["document_id"]] = doc_counts.get(row["document_id"], 0) + 1
        sorted_docs = sorted(doc_counts)
        expected_docs = (
            [d for d in sorted_docs if 4 <= doc_counts[d] <= 9][:1]
            + [d for d in sorted_docs if 10 <= doc_counts[d] <= 20][:2]
            + [d for d in sorted_docs if 21 <= doc_counts[d] <= 23][:1]
            + [d for d in sorted_docs if 24 <= doc_counts[d] <= 25][:1]
        )
        self.assertEqual(pilot_a["document_ids"], expected_docs)
        self.assertEqual(pilot_a["total_pages"], 85)
        self.assertEqual(
            pilot_a["total_pages"],
            sum(pilot_a["page_counts"].values()),
        )
        self.assertEqual(
            pilot_a["buckets"],
            {
                "4_9": expected_docs[0:1],
                "10_20": expected_docs[1:3],
                "21_23": expected_docs[3:4],
                "24_25": expected_docs[4:5],
            },
        )

        # Missing bucket must raise ValueError.
        only_short = [r for r in rows if doc_counts[r["document_id"]] <= 9]
        with self.assertRaises(ValueError):
            hc.select_pilot_documents(only_short)

        # Full 5,385-page round-trip mapping check + external_test172.native_pages parity.
        all_page_ids = [r["page_id"] for r in rows]
        mapping_res = hc.verify_5385_page_mapping(rows, existing_image_page_ids=all_page_ids)
        self.assertTrue(mapping_res["passed"])
        self.assertEqual(mapping_res["page_count"], 5385)
        self.assertEqual(mapping_res["document_count"], 292)
        self.assertEqual(mapping_res["collisions"], 0)
        self.assertEqual(mapping_res["roundtrip_errors"], 0)
        self.assertEqual(mapping_res["missing_images"], 0)
        self.assertEqual(mapping_res["extra_images"], 0)

        pages_dict = {r["page_id"]: r for r in rows}
        aliases = external_test172.native_pages(pages_dict)
        for r in rows:
            fname = f"{r['document_id']}_{r['page_number']}.png"
            self.assertEqual(aliases[fname], r["page_id"])

        # Missing/extra images must be reported cleanly with passed=False.
        missing_res = hc.verify_5385_page_mapping(rows, existing_image_page_ids=all_page_ids[:-1])
        self.assertFalse(missing_res["passed"])
        self.assertEqual(missing_res["missing_images"], 1)
        self.assertEqual(missing_res["extra_images"], 0)

        # Check heaven_common.py stays pure stdlib at top level.
        common_src = (EVIDENCE_DIR / "heaven_common.py").read_text(encoding="utf-8")
        tree = ast.parse(common_src)
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertFalse(top_imports & {"numpy", "torch", "pandas", "pyarrow", "cv2", "modal"})

    def test_naive_concat_shim_fixes_nameerror_and_counts_invocations(self) -> None:
        written_buffers: dict[str, np.ndarray] = {}

        def fake_resize(img: np.ndarray, dsize: tuple[int, int]) -> np.ndarray:
            w, h = dsize
            out = np.zeros((h, w, img.shape[2]), dtype=img.dtype)
            copy_h = min(h, img.shape[0])
            copy_w = min(w, img.shape[1])
            out[:copy_h, :copy_w] = img[:copy_h, :copy_w]
            return out

        def fake_imwrite(path: str, img: np.ndarray) -> bool:
            written_buffers[str(path)] = img.copy()
            return True

        mock_utils = types.ModuleType("mock_heaven_vspage_utils")
        mock_utils.np = np
        mock_utils.cv2 = types.SimpleNamespace(resize=fake_resize, imwrite=fake_imwrite)

        def buggy_naive_concat(images, output_path):  # mimics indexing/vs-page/utils.py:89-115
            widths = [img.shape[1] for img in page_imgs]  # noqa: F821
            heights = [img.shape[0] for img in page_imgs]  # noqa: F821
            total_width = sum(widths)
            total_height = sum(heights)
            if total_width > total_height:
                min_width = min(widths)
                resized = [
                    mock_utils.cv2.resize(
                        img, (min_width, int(img.shape[0] * min_width / img.shape[1]))
                    )
                    for img in page_imgs  # noqa: F821
                ]
                concatenated = np.vstack(resized)
            else:
                min_height = min(heights)
                resized = [
                    mock_utils.cv2.resize(
                        img, (int(img.shape[1] * min_height / img.shape[0]), min_height)
                    )
                    for img in page_imgs  # noqa: F821
                ]
                concatenated = np.hstack(resized)
            mock_utils.cv2.imwrite(output_path, concatenated)
            return concatenated

        mock_utils.naive_concat = buggy_naive_concat
        img_wide_a = np.full((10, 40, 3), 11, dtype=np.uint8)
        img_wide_b = np.full((12, 20, 3), 22, dtype=np.uint8)

        # Unpatched upstream implementation raises NameError on page_imgs.
        with self.assertRaises(NameError):
            mock_utils.naive_concat([img_wide_a, img_wide_b], "fail.png")

        tracker = hc.install_naive_concat_shim(mock_utils)
        self.assertEqual(tracker["invocations"], 0)
        self.assertEqual(tracker["written_paths"], [])

        # Case A: total_width (60) > total_height (22) -> vertical stack at min_width=20.
        vert = mock_utils.naive_concat([img_wide_a, img_wide_b], "out/vert.png")
        self.assertEqual(vert.shape, (5 + 12, 20, 3))
        self.assertEqual(tracker["invocations"], 1)
        self.assertEqual(tracker["written_paths"], ["out/vert.png"])
        self.assertIn("out/vert.png", written_buffers)

        # Case B: total_width (20) <= total_height (60) -> horizontal stack at min_height=20.
        img_tall_a = np.full((40, 10, 3), 33, dtype=np.uint8)
        img_tall_b = np.full((20, 10, 3), 44, dtype=np.uint8)
        horiz = mock_utils.naive_concat([img_tall_a, img_tall_b], "out/horiz.png")
        self.assertEqual(horiz.shape, (20, 5 + 10, 3))
        self.assertEqual(tracker["invocations"], 2)
        self.assertEqual(tracker["written_paths"], ["out/vert.png", "out/horiz.png"])

        # Verify all 4 Assemble branches and exact thresholds.
        self.assertEqual(hc.classify_assemble_branch(0, 1), "case1_naive_concat")
        self.assertEqual(hc.classify_assemble_branch(3, 3), "case1_naive_concat")
        self.assertEqual(hc.classify_assemble_branch(3, 4), "case1_grid_concat")
        self.assertEqual(hc.classify_assemble_branch(4, 3), "case2_single_vspage")
        self.assertEqual(hc.classify_assemble_branch(4, 20), "case2_single_vspage")
        self.assertEqual(hc.classify_assemble_branch(4, 21), "case3_chunked_vspage")

    def test_expand_candidates_single_query_matches_m28_expansion_bit_exact(self) -> None:
        # Construct canonical M2.6 page IDs across 4 documents with exact score & RRF ties.
        page_ids = [
            "doc_a_page_0001",
            "doc_a_page_0002",
            "doc_a_page_0003",
            "doc_b_page_0001",
            "doc_b_page_0002",
            "doc_b_page_0003",
            "doc_c_page_0001",
            "doc_c_page_0002",
            "doc_d_page_0001",
            "doc_d_page_0002",
        ]
        docs = document_ids(page_ids)
        query_ids = ["q_ties_spare", "q_ties_cap"]

        # q0: ties within channels and exact max_page_rrf tie between doc_a and doc_b
        # (doc_a_page_0001 and doc_b_page_0001 get identical channel tuples -> tie-break doc_a asc).
        bm25 = np.array(
            [
                [5.0, 1.0, 1.0, 5.0, 2.0, 0.5, 4.0, 3.0, 4.0, 0.1],
                [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        dense = np.array(
            [
                [0.8, 0.2, 0.2, 0.8, 0.1, 0.4, 0.9, 0.3, 0.7, 0.1],
                [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.0],
            ],
            dtype=np.float64,
        )
        visual = np.array(
            [
                [12.0, 1.0, 1.0, 12.0, 5.0, 4.0, 10.0, 6.0, 11.0, 0.2],
                [1.0, 2.0, 9.0, 3.0, 8.0, 4.0, 7.0, 5.0, 6.0, 0.1],
            ],
            dtype=np.float64,
        )

        for top_k in (2, 3):
            expected_bundle = build_expanded_candidates(
                {"bm25": bm25, "dense": dense, "visual": visual},
                query_ids,
                page_ids,
                top_k=top_k,
            )
            for q_idx, qid in enumerate(query_ids):
                actual = hc.expand_candidates_single_query(
                    bm25[q_idx],
                    dense[q_idx],
                    visual[q_idx],
                    page_ids,
                    docs,
                    top_k=top_k,
                    rrf_k=60,
                )
                exp_rows = [r for r in expected_bundle["raw_rows"] if r["query_id"] == qid]
                exp_summary = next(
                    s for s in expected_bundle["query_summaries"] if s["query_id"] == qid
                )
                exp_page_ids = [r["page_id"] for r in exp_rows]
                exp_raw = np.array(
                    [[r["bm25_score"], r["dense_score"], r["visual_score"]] for r in exp_rows],
                    dtype=np.float64,
                )

                self.assertEqual(actual["page_ids"], exp_page_ids)
                self.assertEqual(actual["indices"], [page_ids.index(p) for p in exp_page_ids])
                self.assertTrue(np.array_equal(actual["raw_matrix"], exp_raw))
                self.assertEqual(
                    actual["selected_document_id"], exp_summary["selected_document_id"]
                )
                self.assertEqual(
                    actual["selected_document_rrf"], exp_summary["selected_document_rrf"]
                )
                self.assertEqual(actual["base_count"], exp_summary["base_count"])
                self.assertEqual(actual["added_count"], exp_summary["added_count"])
                self.assertEqual(actual["final_count"], exp_summary["final_count"])

    def test_heaven_3eea5ca6_single_query_matches_batch_l2_norm_and_handles_empty_pos_splits(
        self,
    ) -> None:
        rng = np.random.default_rng(12345)
        n_pages = 30
        n_chunks = 18
        d_dse = 16
        d_col = 12
        s_patches = 8
        page_ids = [f"doc_{i // 3:02d}_page_{i % 3 + 1:04d}" for i in range(n_pages)]

        # Include single-chunk and multi-chunk pages.
        page_to_chunk_indices = []
        for i in range(n_pages):
            c0 = i % n_chunks
            if i % 4 == 0:
                page_to_chunk_indices.append([c0, (c0 + 5) % n_chunks])
            else:
                page_to_chunk_indices.append([c0])

        vs_page_emb = _l2_norm_rows(rng.standard_normal((n_chunks, d_dse)))
        page_emb = _l2_norm_rows(rng.standard_normal((n_pages, d_dse)))
        image_emb = _l2_norm_rows(rng.standard_normal((n_pages, s_patches, d_col)))

        # 4 queries: normal, 0-noun (empty q_key), 0-non-noun (empty q_non_key), both empty.
        q_dse_batch = _l2_norm_rows(rng.standard_normal((4, d_dse)))
        q_key_list = [
            _l2_norm_rows(rng.standard_normal((5, d_col))),
            np.zeros((0, d_col), dtype=np.float64),
            _l2_norm_rows(rng.standard_normal((3, d_col))),
            np.zeros((0, d_col), dtype=np.float64),
        ]
        q_non_key_list = [
            _l2_norm_rows(rng.standard_normal((4, d_col))),
            _l2_norm_rows(rng.standard_normal((4, d_col))),
            np.zeros((0, d_col), dtype=np.float64),
            np.zeros((0, d_col), dtype=np.float64),
        ]

        batch_out = hc.score_heaven_3eea5ca6_batch(
            q_dse_batch,
            vs_page_emb,
            page_emb,
            page_to_chunk_indices,
            q_key_list,
            q_non_key_list,
            image_emb,
            page_ids,
            alpha=0.1,
            filter_ratio_stage1=0.5,
            k=20,
            filter_ratio_stage2=0.25,
            beta=0.3,
            top_k_out=10,
        )

        for q_idx in range(4):
            single_out = hc.score_heaven_3eea5ca6_single_query(
                q_dse_batch[q_idx],
                vs_page_emb,
                page_emb,
                page_to_chunk_indices,
                q_key_list[q_idx],
                q_non_key_list[q_idx],
                image_emb,
                page_ids,
                alpha=0.1,
                filter_ratio_stage1=0.5,
                k=20,
                filter_ratio_stage2=0.25,
                beta=0.3,
                top_k_out=10,
            )
            self.assertTrue(np.all(np.isfinite(single_out["final_scores"])))
            max_diff = float(
                np.max(np.abs(single_out["final_scores"] - batch_out["final_scores"][q_idx]))
            )
            self.assertLessEqual(max_diff, 1e-6)
            self.assertEqual(
                single_out["top20_page_ids"], batch_out["results"][q_idx]["top20_page_ids"]
            )
            self.assertEqual(
                single_out["stage1_top200_page_ids"],
                batch_out["results"][q_idx]["stage1_top200_page_ids"],
            )
            self.assertEqual(
                single_out["stage2_top50_page_ids"],
                batch_out["results"][q_idx]["stage2_top50_page_ids"],
            )

        # Query 3 (both empty key and non-key): stage-2 contribution is exactly 0, finite scores.
        q3_single = hc.score_heaven_3eea5ca6_single_query(
            q_dse_batch[3],
            vs_page_emb,
            page_emb,
            page_to_chunk_indices,
            q_key_list[3],
            q_non_key_list[3],
            image_emb,
            page_ids,
            k=20,
            top_k_out=10,
        )
        self.assertTrue(np.all(np.isfinite(q3_single["final_scores"])))
        self.assertAlmostEqual(float(np.linalg.norm(q3_single["final_scores"])), 0.3, places=10)

        # Prove omitting full-corpus L2 normalization diverges in scores and ranking.
        unnorm_scores = _naive_heaven_reference_no_l2(
            q_dse=q_dse_batch[0],
            vs_page_emb=vs_page_emb,
            page_emb=page_emb,
            page_to_chunk_indices=page_to_chunk_indices,
            q_key=q_key_list[0],
            q_non_key=q_non_key_list[0],
            image_emb=image_emb,
            page_ids=page_ids,
            k=20,
        )
        canon_out = hc.score_heaven_3eea5ca6_single_query(
            q_dse_batch[0],
            vs_page_emb,
            page_emb,
            page_to_chunk_indices,
            q_key_list[0],
            q_non_key_list[0],
            image_emb,
            page_ids,
            k=20,
            top_k_out=10,
        )
        self.assertGreater(
            float(np.max(np.abs(unnorm_scores - canon_out["final_scores"]))),
            0.5,
        )

        # Nested Python lists/tuples in q_key_list must coerce identically, and 0-D scalars raise ValueError.
        nested_q_key_list = [
            q_key_list[0].tolist(),
            q_key_list[1],
            tuple(tuple(row) for row in q_key_list[2].tolist()),
            q_key_list[3],
        ]
        nested_batch = hc.score_heaven_3eea5ca6_batch(
            q_dse_batch,
            vs_page_emb,
            page_emb,
            page_to_chunk_indices,
            nested_q_key_list,
            q_non_key_list,
            image_emb,
            page_ids,
            alpha=0.1,
            filter_ratio_stage1=0.5,
            k=20,
            filter_ratio_stage2=0.25,
            beta=0.3,
            top_k_out=10,
        )
        self.assertLessEqual(
            float(np.max(np.abs(nested_batch["final_scores"] - batch_out["final_scores"]))),
            1e-12,
        )
        for bad_scalar in (np.array(1.0), 1.0):
            with self.assertRaises(ValueError):
                hc.score_heaven_3eea5ca6_batch(
                    q_dse_batch[:1],
                    vs_page_emb,
                    page_emb,
                    page_to_chunk_indices,
                    [bad_scalar],
                    q_non_key_list[:1],
                    image_emb,
                    page_ids,
                    k=20,
                    top_k_out=10,
                )

    def test_abba_schedule_172_is_86_86_balanced_and_rejects_skew(self) -> None:
        sched_a = hc.build_abba_schedule(hc.QUERY_COUNT, seed=hc.ABBA_SEED)
        sched_b = hc.build_abba_schedule(hc.QUERY_COUNT, seed=hc.ABBA_SEED)
        self.assertEqual(sched_a, sched_b)
        self.assertEqual(len(sched_a), 172)

        balance = hc.verify_abba_balance(sched_a)
        self.assertTrue(balance["balanced"])
        self.assertEqual(balance["total_queries"], 172)
        self.assertEqual(balance["complete_blocks"], 86)
        self.assertEqual(balance["partial_tail_count"], 0)
        self.assertEqual(
            balance["first_position_counts"],
            {"f9_live": 86, "static_qwen4b_live": 86},
        )

        # Global 86/86 skew within blocks must still fail balance check.
        block_skewed = [["f9_live", "static_qwen4b_live"]] * 86 + [
            ["static_qwen4b_live", "f9_live"]
        ] * 86
        skew_res = hc.verify_abba_balance(block_skewed)
        self.assertFalse(skew_res["balanced"])

        # Odd tail is flagged cleanly.
        odd_sched = hc.build_abba_schedule(5, seed=hc.ABBA_SEED)
        odd_res = hc.verify_abba_balance(odd_sched)
        self.assertFalse(odd_res["balanced"])
        self.assertEqual(odd_res["complete_blocks"], 2)
        self.assertEqual(odd_res["partial_tail_count"], 1)

        # Invalid arm permutation raises ValueError.
        with self.assertRaises(ValueError):
            hc.verify_abba_balance([["f9_live", "f9_live"]])

    def test_budget_ledger_escrow_cap_350_and_full_timeout_billing(self) -> None:
        self.assertAlmostEqual(hc.CAP_USD, 3.50, places=12)
        self.assertAlmostEqual(hc.L4_RATE_USD_PER_S, 0.000206, places=12)
        self.assertEqual(hc.OVERHEAD_BUFFER_SECONDS, 120)

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "budget-ledger.json"
            init_summary = hc.load_or_init_ledger(ledger_path)
            self.assertAlmostEqual(init_summary["cap_usd"], 3.50, places=12)
            self.assertAlmostEqual(init_summary["remaining_usd"], 3.50, places=12)
            self.assertEqual(init_summary["active_jobs"], 0)

            # Job 1: reserve 600s + 120s overhead, complete with local_wall > container_wall.
            r1 = hc.reserve_job(
                ledger_path,
                job_id="pilot-heaven",
                phase="pilot",
                timeout_seconds=600,
                notes="pilot check",
            )
            self.assertEqual(r1["active_jobs"], 1)
            self.assertAlmostEqual(r1["active_reserved_usd"], 720 * 0.000206, places=12)

            c1 = hc.reconcile_job(
                ledger_path,
                job_id="pilot-heaven",
                status="completed",
                container_wall_seconds=100.2,
                local_wall_seconds=115.7,
            )
            self.assertEqual(c1["completed_jobs"], 1)
            self.assertEqual(c1["active_jobs"], 0)
            self.assertAlmostEqual(c1["active_reserved_usd"], 0.0, places=12)
            self.assertAlmostEqual(c1["reconciled_usd"], 115.7 * 0.000206, places=12)

            # Job 2: timeout_or_cancelled bills 100% of reserved_seconds = timeout + 120.
            hc.reserve_job(
                ledger_path,
                job_id="b1-attempt-1",
                phase="B1",
                timeout_seconds=500,
            )
            c2 = hc.reconcile_job(
                ledger_path,
                job_id="b1-attempt-1",
                status="timeout_or_cancelled",
                local_wall_seconds=501.0,
                error="Modal TimeoutError",
            )
            expected_reconciled = (115.7 + 620.0) * 0.000206
            self.assertEqual(c2["timeout_or_cancelled_jobs"], 1)
            self.assertAlmostEqual(c2["reconciled_usd"], expected_reconciled, places=12)

            # Duplicate job_id must be rejected.
            with self.assertRaises(ValueError):
                hc.reserve_job(ledger_path, job_id="b1-attempt-1", phase="B1", timeout_seconds=300)

            # Attempting to exceed $3.50 cap raises BudgetExceededError without mutating file.
            before_bytes = ledger_path.read_bytes()
            with self.assertRaises(hc.BudgetExceededError):
                hc.reserve_job(
                    ledger_path,
                    job_id="too-expensive",
                    phase="B4",
                    timeout_seconds=17000,
                )
            self.assertEqual(ledger_path.read_bytes(), before_bytes)

    def test_forecast_full_run_escrow_includes_c1a_batch_and_blocks_over_350(self) -> None:
        pilot_metrics = {
            "dla_pages_per_s": 25.0,
            "assemble_pages_per_s": 40.0,
            "vspage_dse_pages_per_s": 30.0,
            "vspage_chunk_ratio": 0.25,
            "dse_pages_per_s": 12.0,
            "colqwen_pages_per_s": 8.0,
            "batch_c1a_seconds_est": 220.0,
            "heaven_online_ms_per_query": 650.0,
            "f9_static_both_arms_ms_per_query": 1900.0,
            "index_overhead_seconds": 120.0,
            "online_load_seconds": 180.0,
        }
        ready = hc.forecast_full_run_escrow(pilot_metrics, ledger_reconciled_usd=0.25)
        self.assertEqual(ready["status"], "READY")
        self.assertTrue(ready["within_cap"])
        self.assertEqual(
            set(ready["groups"]),
            {"B1", "B2", "B3", "B4", "C1a", "C1b", "C2"},
        )
        self.assertIn("C1a", ready["groups"])
        self.assertGreater(ready["groups"]["C1a"]["worst_case_escrow_usd"], 0.0)
        self.assertTrue(1 <= ready["shards"]["B3"] <= 3)
        self.assertTrue(1 <= ready["shards"]["B4"] <= 3)
        for job in ready["jobs"]:
            self.assertGreaterEqual(
                job["timeout_seconds"],
                max(300, math.ceil(1.6 * job["est_seconds"])),
            )

        # Increasing batch_c1a_seconds_est must increase worst-case escrow (C1a is accounted for).
        slower_c1a = dict(pilot_metrics, batch_c1a_seconds_est=800.0)
        ready_slower = hc.forecast_full_run_escrow(slower_c1a, ledger_reconciled_usd=0.25)
        self.assertGreater(
            ready_slower["worst_case_escrow_remaining_usd"],
            ready["worst_case_escrow_remaining_usd"],
        )

        # Exceeding $3.50 cap must block cleanly.
        blocked = hc.forecast_full_run_escrow(pilot_metrics, ledger_reconciled_usd=3.10)
        self.assertFalse(blocked["within_cap"])
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertGreater(blocked["projected_total_escrow_usd"], hc.CAP_USD)

    def test_cluster_bootstrap_deterministic_and_zero_variance_when_k_equals_1(self) -> None:
        qids = ["q1", "q2", "q3", "q4", "q5"]
        page_to_doc = {
            "p1": "docA",
            "p2": "docA",
            "p3": "docB",
            "p4": "docC",
        }
        qrels = {
            "q1": {"p1": 1.0},
            "q2": {"p2": 1.0, "p3": 1.0},
            "q3": {"p3": 2.0},
            "q4": {"p4": 1.0},
            "q5": {"p4": 0.0},
        }
        clusters = hc.build_connected_doc_clusters(qids, qrels, page_to_doc)
        self.assertEqual(clusters, [["q1", "q2", "q3"], ["q4"], ["q5"]])

        vals_a = {"q1": 1.0, "q2": 0.8, "q3": 0.6, "q4": 0.9, "q5": 0.5}
        vals_b = {"q1": 0.7, "q2": 0.8, "q3": 0.9, "q4": 0.4, "q5": 0.5}

        ci1 = hc.paired_cluster_bootstrap(vals_a, vals_b, clusters, draws=500, seed=hc.BOOTSTRAP_SEED)
        ci2 = hc.paired_cluster_bootstrap(vals_a, vals_b, clusters, draws=500, seed=hc.BOOTSTRAP_SEED)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1["n_queries"], 5)
        self.assertEqual(ci1["n_clusters"], 3)
        self.assertEqual(ci1["wins_a"], 2)  # q1 (+0.3), q4 (+0.5)
        self.assertEqual(ci1["ties"], 2)  # q2 (0.0), q5 (0.0)
        self.assertEqual(ci1["losses_a"], 1)  # q3 (-0.3)
        self.assertAlmostEqual(ci1["mean"], (0.3 + 0.0 - 0.3 + 0.5 + 0.0) / 5, places=12)

        # Single cluster (k=1) with heterogeneous query values must yield exact zero variance.
        single_cluster = [qids]
        k1 = hc.cluster_bootstrap_ci(vals_a, single_cluster, draws=200, seed=hc.BOOTSTRAP_SEED)
        expected_mean = sum(vals_a.values()) / len(vals_a)
        self.assertEqual(k1["n_clusters"], 1)
        self.assertEqual(k1["n_queries"], 5)
        self.assertAlmostEqual(k1["mean"], expected_mean, places=12)
        self.assertEqual(k1["ci95_low"], k1["mean"])
        self.assertEqual(k1["ci95_high"], k1["mean"])


if __name__ == "__main__":
    unittest.main()
