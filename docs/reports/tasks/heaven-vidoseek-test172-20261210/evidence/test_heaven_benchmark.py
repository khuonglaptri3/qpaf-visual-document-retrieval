"""TDD unit-test suite for Mục 5 HEAVEN vs F9 vs static+Qwen4B on ViDoSeek TEST-172."""

from __future__ import annotations

import ast
import contextlib
import copy
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from statistics import mean, median, quantiles
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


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
import heaven_eval as he  # noqa: E402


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
        self.assertAlmostEqual(hc.INITIAL_CAP_USD, 3.50, places=12)
        self.assertAlmostEqual(hc.CAP_USD, 8.00, places=12)
        self.assertAlmostEqual(hc.L4_RATE_USD_PER_S, 0.000206, places=12)
        self.assertEqual(hc.OVERHEAD_BUFFER_SECONDS, 120)

        with tempfile.TemporaryDirectory() as tmp:
            default_ledger_path = Path(tmp) / "default-ledger.json"
            default_summary = hc.load_or_init_ledger(default_ledger_path)
            self.assertAlmostEqual(default_summary["cap_usd"], 8.00, places=12)
            self.assertAlmostEqual(default_summary["remaining_usd"], 8.00, places=12)

            ledger_path = Path(tmp) / "budget-ledger.json"
            init_summary = hc.load_or_init_ledger(ledger_path, cap_usd=3.50)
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
        ready = hc.forecast_full_run_escrow(pilot_metrics, ledger_reconciled_usd=0.25, cap_usd=3.50)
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
        ready_slower = hc.forecast_full_run_escrow(slower_c1a, ledger_reconciled_usd=0.25, cap_usd=3.50)
        self.assertGreater(
            ready_slower["worst_case_escrow_remaining_usd"],
            ready["worst_case_escrow_remaining_usd"],
        )

        # Exceeding $3.50 cap must block cleanly.
        blocked = hc.forecast_full_run_escrow(pilot_metrics, ledger_reconciled_usd=3.10, cap_usd=3.50)
        self.assertFalse(blocked["within_cap"])
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertGreater(blocked["projected_total_escrow_usd"], 3.50)

        # Exceeding default $8.00 cap must also block cleanly.
        blocked_8 = hc.forecast_full_run_escrow(pilot_metrics, ledger_reconciled_usd=7.50)
        self.assertFalse(blocked_8["within_cap"])
        self.assertEqual(blocked_8["status"], "BLOCKED")
        self.assertGreater(blocked_8["projected_total_escrow_usd"], hc.CAP_USD)

    def test_forecast_full_run_escrow_shards_slow_dla_and_uses_separate_f9_online_load_seconds(
        self,
    ) -> None:
        base_metrics = {
            "dla_pages_per_s": 1.54,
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
        res_base = hc.forecast_full_run_escrow(
            base_metrics,
            ledger_reconciled_usd=0.81576,
            heaven_online_load_seconds=60.0,
            f9_online_load_seconds=120.0,
        )
        b1_shards = res_base["shards"]["B1"]
        self.assertEqual(b1_shards, 4)
        b1_jobs = [job for job in res_base["jobs"] if job["group"] == "B1"]
        b1_job_ids = [job["job_id"] for job in b1_jobs]
        self.assertEqual(
            b1_job_ids,
            [*(f"b1-dla-shard-{i}" for i in range(b1_shards)), "b1-dla-merge"],
        )
        for shard_job in b1_jobs[:-1]:
            self.assertLessEqual(shard_job["timeout_seconds"], hc._SHARD_TIMEOUT_TARGET_S)

        # Shard count must account for index_overhead_seconds + safety_multiplier (not raw encode time).
        overhead_driven = hc.forecast_full_run_escrow(
            dict(base_metrics, dla_pages_per_s=3.2, index_overhead_seconds=400.0),
            ledger_reconciled_usd=0.81576,
        )
        self.assertEqual(overhead_driven["shards"]["B1"], 3)
        for shard_job in [j for j in overhead_driven["jobs"] if j["group"] == "B1"][:-1]:
            self.assertLessEqual(shard_job["timeout_seconds"], hc._SHARD_TIMEOUT_TARGET_S)

        # Fast DLA stays single-job without merge.
        fast_dla = hc.forecast_full_run_escrow(
            dict(base_metrics, dla_pages_per_s=25.0),
            ledger_reconciled_usd=0.81576,
        )
        self.assertEqual(fast_dla["shards"]["B1"], 1)
        self.assertEqual(
            [job["job_id"] for job in fast_dla["jobs"] if job["group"] == "B1"],
            ["b1-dla"],
        )

        # Changing f9_online_load_seconds must affect ONLY c2-f9-static-online, NOT C1a/C1b.
        res_f9_slow = hc.forecast_full_run_escrow(
            base_metrics,
            ledger_reconciled_usd=0.81576,
            heaven_online_load_seconds=60.0,
            f9_online_load_seconds=420.0,
        )
        jobs_base = {job["job_id"]: job for job in res_base["jobs"]}
        jobs_slow = {job["job_id"]: job for job in res_f9_slow["jobs"]}
        self.assertEqual(jobs_slow["c1a-heaven-batch"]["est_seconds"], jobs_base["c1a-heaven-batch"]["est_seconds"])
        self.assertEqual(jobs_slow["c1b-heaven-online"]["est_seconds"], jobs_base["c1b-heaven-online"]["est_seconds"])
        self.assertAlmostEqual(
            jobs_slow["c2-f9-static-online"]["est_seconds"] - jobs_base["c2-f9-static-online"]["est_seconds"],
            300.0,
            places=9,
        )

    def test_forecast_full_run_escrow_shards_slow_dse_within_1800s(self) -> None:
        # Attempt 3 measured DSEEncoder at 0.68 pages/s (~7,919s for 5,385 pages)
        # and ColQwen25Encoder at 1.70 pages/s (~3,168s for 5,385 pages).
        attempt3_metrics = {
            "dla_pages_per_s": 5.40,
            "assemble_pages_per_s": 7.40,
            "vspage_dse_pages_per_s": 6.50,
            "vspage_chunk_ratio": 7.0 / 85.0,
            "dse_pages_per_s": 0.68,
            "colqwen_pages_per_s": 1.70,
            "batch_c1a_seconds_est": 220.0,
            "heaven_online_ms_per_query": 650.0,
            "f9_static_both_arms_ms_per_query": 1900.0,
            "index_overhead_seconds": 120.0,
            "online_load_seconds": 180.0,
        }
        forecast = hc.forecast_full_run_escrow(attempt3_metrics, ledger_reconciled_usd=1.11240)
        self.assertEqual(forecast["shards"]["B3"], 8)
        self.assertEqual(forecast["shards"]["B4"], 4)
        b3_jobs = [job for job in forecast["jobs"] if job["group"] == "B3"]
        b4_jobs = [job for job in forecast["jobs"] if job["group"] == "B4"]
        self.assertEqual(
            [job["job_id"] for job in b3_jobs],
            [*(f"b3-dse-shard-{i}" for i in range(8)), "b3-dse-merge"],
        )
        self.assertEqual(
            [job["job_id"] for job in b4_jobs],
            [*(f"b4-colqwen-shard-{i}" for i in range(4)), "b4-colqwen-merge"],
        )
        for shard_job in b3_jobs[:-1]:
            self.assertLessEqual(shard_job["timeout_seconds"], hc._SHARD_TIMEOUT_TARGET_S)
        for shard_job in b4_jobs[:-1]:
            self.assertLessEqual(shard_job["timeout_seconds"], hc._SHARD_TIMEOUT_TARGET_S)

        # Slower ColQwen2.5 (0.90 pages/s) should also shard up to 6 within 1800s.
        slow_colqwen = hc.forecast_full_run_escrow(
            dict(attempt3_metrics, colqwen_pages_per_s=0.90),
            ledger_reconciled_usd=1.11240,
        )
        self.assertEqual(slow_colqwen["shards"]["B4"], 6)
        for shard_job in [j for j in slow_colqwen["jobs"] if j["group"] == "B4"][:-1]:
            self.assertLessEqual(shard_job["timeout_seconds"], hc._SHARD_TIMEOUT_TARGET_S)

        # Verify worker shard decorators allow 4+ containers and run_heaven_mode supports 8/6 shards.
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=True)
        self.assertGreaterEqual(hw.app.functions["index_b3_dse_shard_remote"]["max_containers"], 4)
        self.assertGreaterEqual(hw.app.functions["index_b4_colqwen_shard_remote"]["max_containers"], 4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cohort_obj = {
                "queries": {"q0": "hello"},
                "pages": [
                    {"page_id": f"doc0_page_{i:04d}", "document_id": "doc0", "page_number": i}
                    for i in range(1, 10)
                ],
            }
            cohort_bytes = json.dumps(cohort_obj).encode("utf-8")
            (cache_dir / "cohort.json").write_bytes(cohort_bytes)
            (cache_dir / "heaven-queries.json").write_text(
                json.dumps([{"id": "q0", "query": "hello", "doc_ids": []}]), encoding="utf-8"
            )
            policy_path = tmp_dir / "policy.json"
            policy_path.write_text(
                json.dumps({"qrels_read": False, "pilot": {"documents": {"document_ids": ["doc0"]}, "queries": []}}),
                encoding="utf-8",
            )
            ledger_path = tmp_dir / "budget-ledger.json"

            hw.app._running_app = object()
            hw.app.remote_handler = lambda name, opts, payload: {"container_wall_seconds": 1.0}
            try:
                with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                    for mode_name, n_shards, shard_fn, merge_fn in (
                        ("index-b3", 8, "index_b3_dse_shard_remote", "index_b3_dse_merge_remote"),
                        ("index-b4", 6, "index_b4_colqwen_shard_remote", "index_b4_colqwen_merge_remote"),
                    ):
                        hw.app.remote_calls.clear()
                        hw.run_heaven_mode(
                            mode=mode_name,
                            policy_path=policy_path,
                            ledger_path=ledger_path,
                            cache_dir=cache_dir,
                            out_path=tmp_dir / f"{mode_name}_{n_shards}.json",
                            num_shards=n_shards,
                            timeout_s=1800,
                        )
                        self.assertEqual(
                            [c[0] for c in hw.app.remote_calls],
                            [shard_fn] * n_shards + [merge_fn],
                        )
                        shard_calls = hw.app.remote_calls[:n_shards]
                        self.assertEqual(
                            {c[2][0]["shard_index"] for c in shard_calls},
                            set(range(n_shards)),
                        )
                        self.assertTrue(
                            all(c[2][0]["num_shards"] == n_shards for c in shard_calls)
                        )
            finally:
                hw.app._running_app = None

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


def _write_jsonl_lf(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    path.write_bytes(text.encode("utf-8"))


def _make_synthetic_eval_bundle(
    root: Path,
    *,
    qids: list[str],
    all_pages: list[str],
    heaven_score_drift: float = 0.0,
    heaven_rank_swap_q0: bool = False,
    replay_include_latency: bool = False,
    sidecar_rank_mismatch: bool = False,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Build consistent 6-ranking + 4-sidecar synthetic fixture for parity and seal tests."""
    rankings_dir = root / "cache"
    rankings_dir.mkdir(parents=True, exist_ok=True)
    schedule = hc.build_abba_schedule(len(qids), seed=hc.ABBA_SEED)

    heaven_batch_rows: list[dict] = []
    heaven_online_rows: list[dict] = []
    f9_live_rows: list[dict] = []
    static_live_rows: list[dict] = []
    heaven_batch_sc: list[dict] = []
    heaven_online_sc: list[dict] = []
    f9_live_sc: list[dict] = []
    static_live_sc: list[dict] = []

    for qi, qid in enumerate(qids):
        top20 = all_pages[:20]
        s1_200 = all_pages[: min(40, len(all_pages))]
        s2_50 = all_pages[: min(25, len(all_pages))]

        # HEAVEN batch scores strictly decreasing so order is top20.
        batch_scores = {pid: 1.0 - 0.01 * idx for idx, pid in enumerate(top20)}
        online_scores = dict(batch_scores)
        if qi == 0 and heaven_score_drift != 0.0:
            online_scores[top20[0]] += heaven_score_drift

        online_top20 = list(top20)
        if qi == 0 and heaven_rank_swap_q0:
            online_top20[0], online_top20[1] = online_top20[1], online_top20[0]
            online_scores[online_top20[0]], online_scores[online_top20[1]] = (
                online_scores[online_top20[1]] + 0.005,
                online_scores[online_top20[0]] - 0.005,
            )

        heaven_batch_rows.append({"query_id": qid, "page_ids": list(top20)})
        heaven_batch_sc.append(
            {
                "query_id": qid,
                "top20_scores": batch_scores,
                "stage1_top200_page_ids": list(s1_200),
                "stage2_top50_page_ids": list(s2_50),
            }
        )

        heaven_online_rows.append(
            {"query_id": qid, "page_ids": online_top20, "latency_ms": 120.0 + qi}
        )
        heaven_online_sc.append(
            {
                "query_id": qid,
                "top20_scores": online_scores,
                "stage1_top200_page_ids": list(s1_200),
                "stage2_top50_page_ids": list(s2_50),
            }
        )

        # F9 and static sidecars + live rankings (exact fuse_scores at lam=0.9 / lam=0.8).
        s1_f9 = {pid: 0.95 - 0.02 * idx for idx, pid in enumerate(top20)}
        qwen_f9 = {pid: -1.0 + 0.15 * ((idx * 7 + qi) % 20) for idx, pid in enumerate(top20)}
        f9_ranked_rows, f9_scores_map = he.build_lam08_replay_rows(
            [
                {
                    "query_id": qid,
                    "stage1_top20_ids": list(top20),
                    "stage1_top20_scores": s1_f9,
                    "qwen_top20_logits": qwen_f9,
                }
            ],
            lam=0.9,
        )
        f9_live_rows.append(
            {
                "query_id": qid,
                "page_ids": f9_ranked_rows[0]["page_ids"],
                "latency_ms": 340.0 + qi,
            }
        )
        f9_sc_row = {
            "query_id": qid,
            "candidate_pool_page_ids": list(s1_200),
            "stage1_top20_ids": list(top20),
            "stage1_top20_scores": s1_f9,
            "qwen_top20_logits": qwen_f9,
            "final_top20_scores": f9_scores_map[qid],
            "arm_order": schedule[qi],
        }
        if qi == 0 and sidecar_rank_mismatch:
            # Tamper final_top20_scores order so sidecar != ranking.
            p_a, p_b = f9_ranked_rows[0]["page_ids"][0], f9_ranked_rows[0]["page_ids"][1]
            f9_sc_row["final_top20_scores"][p_b] = f9_sc_row["final_top20_scores"][p_a] + 1.0
        f9_live_sc.append(f9_sc_row)

        s1_st = {pid: 0.90 - 0.02 * idx for idx, pid in enumerate(top20)}
        qwen_st = {pid: -0.5 + 0.12 * ((idx * 3 + qi) % 20) for idx, pid in enumerate(top20)}
        st_ranked_rows, st_scores_map = he.build_lam08_replay_rows(
            [
                {
                    "query_id": qid,
                    "stage1_top20_ids": list(top20),
                    "stage1_top20_scores": s1_st,
                    "qwen_top20_logits": qwen_st,
                }
            ],
            lam=0.8,
        )
        static_live_rows.append(
            {
                "query_id": qid,
                "page_ids": st_ranked_rows[0]["page_ids"],
                "latency_ms": 310.0 + qi,
            }
        )
        static_live_sc.append(
            {
                "query_id": qid,
                "candidate_pool_page_ids": list(s1_200),
                "stage1_top20_ids": list(top20),
                "stage1_top20_scores": s1_st,
                "qwen_top20_logits": qwen_st,
                "final_top20_scores": st_scores_map[qid],
                "arm_order": schedule[qi],
            }
        )

    f9_rep_rows, _ = he.build_lam08_replay_rows(f9_live_sc, lam=0.8)
    st_rep_rows, _ = he.build_lam08_replay_rows(static_live_sc, lam=0.8)
    if replay_include_latency:
        st_rep_rows[0]["latency_ms"] = None

    rankings_paths = {
        "heaven-batch": rankings_dir / "heaven-batch-rankings.jsonl",
        "heaven-online": rankings_dir / "heaven-online-rankings.jsonl",
        "f9-live": rankings_dir / "f9-live-rankings.jsonl",
        "static-qwen4b-live": rankings_dir / "static-qwen4b-live-rankings.jsonl",
        "f9-replay-lam08": rankings_dir / "f9-replay-lam08-rankings.jsonl",
        "static-qwen4b-replay-lam08": rankings_dir / "static-qwen4b-replay-lam08-rankings.jsonl",
    }
    sidecar_paths = {
        "heaven-batch": rankings_dir / "heaven-batch-sidecar.jsonl",
        "heaven-online": rankings_dir / "heaven-online-sidecar.jsonl",
        "f9-live": rankings_dir / "f9-live-sidecar.jsonl",
        "static-qwen4b-live": rankings_dir / "static-qwen4b-live-sidecar.jsonl",
    }

    _write_jsonl_lf(rankings_paths["heaven-batch"], heaven_batch_rows)
    _write_jsonl_lf(rankings_paths["heaven-online"], heaven_online_rows)
    _write_jsonl_lf(rankings_paths["f9-live"], f9_live_rows)
    _write_jsonl_lf(rankings_paths["static-qwen4b-live"], static_live_rows)
    _write_jsonl_lf(rankings_paths["f9-replay-lam08"], f9_rep_rows)
    _write_jsonl_lf(rankings_paths["static-qwen4b-replay-lam08"], st_rep_rows)

    _write_jsonl_lf(sidecar_paths["heaven-batch"], heaven_batch_sc)
    _write_jsonl_lf(sidecar_paths["heaven-online"], heaven_online_sc)
    _write_jsonl_lf(sidecar_paths["f9-live"], f9_live_sc)
    _write_jsonl_lf(sidecar_paths["static-qwen4b-live"], static_live_sc)
    return rankings_paths, sidecar_paths


class TestHeavenEval(unittest.TestCase):
    def test_build_lam08_replay_omits_latency_key_and_matches_live_static_within_1e12(self) -> None:
        # Include constant-logit query and tie-break by ascending page_id.
        pages = [f"doc_p_{i:02d}" for i in range(20)]
        s1_q1 = {p: 0.9 - 0.03 * i for i, p in enumerate(pages)}
        qwen_q1 = {p: -2.0 + 0.35 * ((i * 5) % 20) for i, p in enumerate(pages)}
        s1_q2 = {p: 0.5 for p in pages}
        qwen_q2 = {p: 1.25 for p in pages}

        sidecar_rows = [
            {
                "query_id": "q1",
                "stage1_top20_ids": list(pages),
                "stage1_top20_scores": s1_q1,
                "qwen_top20_logits": qwen_q1,
            },
            {
                "query_id": "q2",
                "stage1_top20_ids": list(reversed(pages)),
                "stage1_top20_scores": s1_q2,
                "qwen_top20_logits": qwen_q2,
            },
        ]

        jsonl_rows, per_q_scores = he.build_lam08_replay_rows(sidecar_rows, lam=0.8)
        self.assertEqual(len(jsonl_rows), 2)
        for row in jsonl_rows:
            self.assertEqual(set(row.keys()), {"query_id", "page_ids"})
            self.assertNotIn("latency_ms", row)
            self.assertNotIn("latency_ms", json.dumps(row))

        # Verify exact fuse_scores formula on q1 within 1e-12.
        s1_arr = np.array([s1_q1[p] for p in pages], dtype=np.float64)
        qw_arr = np.array([qwen_q1[p] for p in pages], dtype=np.float64)
        s1_mm = (s1_arr - s1_arr.min()) / (s1_arr.max() - s1_arr.min())
        qw_mm = (qw_arr - qw_arr.min()) / (qw_arr.max() - qw_arr.min())
        expected_q1 = 2.0 + 0.2 * s1_mm + 0.8 * qw_mm
        expected_order_q1 = [
            pages[i] for i in sorted(range(20), key=lambda idx: (-float(expected_q1[idx]), pages[idx]))
        ]
        self.assertEqual(jsonl_rows[0]["page_ids"], expected_order_q1)
        for idx, pid in enumerate(pages):
            self.assertLessEqual(abs(per_q_scores["q1"][pid] - float(expected_q1[idx])), 1e-12)

        # Constant scores across all 20 candidates map to 2.0 and tie-break ascending by page_id.
        self.assertEqual(jsonl_rows[1]["page_ids"], sorted(pages))
        for pid in pages:
            self.assertAlmostEqual(per_q_scores["q2"][pid], 2.0, places=12)

        # Verify verify_f9_gate_parity on synthetic parquet + real frozen-policy qpaf_sa state_dict.
        frozen_policy = (
            REPO_ROOT
            / "docs"
            / "reports"
            / "tasks"
            / "qpaf-controlled-ablation-20261209"
            / "evidence"
            / "frozen-policy.json"
        )
        policy_data = json.loads(frozen_policy.read_bytes().decode("utf-8"))
        sa_sd = policy_data["transfer"]["state_dicts"]["qpaf_sa"]
        anchor = np.asarray(policy_data["transfer"]["anchor"], dtype=np.float64)
        rng = np.random.default_rng(2026)
        raw_mat = rng.normal(size=(6, 3))
        sub_pages = pages[:6]
        q_texts = {"q_syn": "Which page reports revenue growth?"}

        expected_sa = he._score_labgate(raw_mat, q_texts["q_syn"], sub_pages, sa_sd)
        norm_mat = (raw_mat - raw_mat.min(axis=0)) / (raw_mat.max(axis=0) - raw_mat.min(axis=0))
        expected_st = norm_mat @ anchor

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pq_path = tmp_dir / "raw_scores.parquet"
            pred_gz = tmp_dir / "test_predictions.csv.gz"
            q_json = tmp_dir / "queries.json"
            q_json.write_text(json.dumps(q_texts), encoding="utf-8")

            table = pa.table(
                {
                    "query_id": ["q_syn"] * 6,
                    "page_id": sub_pages,
                    "bm25_score": raw_mat[:, 0],
                    "dense_score": raw_mat[:, 1],
                    "visual_score": raw_mat[:, 2],
                }
            )
            pq.write_table(table, pq_path)

            with gzip.open(pred_gz, "wt", encoding="utf-8", newline="") as gz:
                writer = csv.writer(gz, lineterminator="\n")
                writer.writerow(["query_id", "page_id", "static", "qarf", "qpaf", "f7_static_qwen4b", "f9_qpaf_qwen4b"])
                for idx, pid in enumerate(sub_pages):
                    writer.writerow(["q_syn", pid, repr(float(expected_st[idx])), "0.0", repr(float(expected_sa[idx])), "0.0", "0.0"])

            parity = he.verify_f9_gate_parity(
                pq_path, pred_gz, frozen_policy, ["q_syn"], tol=1e-12, queries_json=q_json
            )
            self.assertTrue(parity["passed"])
            self.assertFalse(parity["qrels_read"])
            self.assertLessEqual(parity["max_abs_diff"], 1e-12)

            # Perturb by 1e-8 -> must reject.
            with gzip.open(pred_gz, "wt", encoding="utf-8", newline="") as gz:
                writer = csv.writer(gz, lineterminator="\n")
                writer.writerow(["query_id", "page_id", "static", "qarf", "qpaf", "f7_static_qwen4b", "f9_qpaf_qwen4b"])
                for idx, pid in enumerate(sub_pages):
                    delta = 1e-8 if idx == 0 else 0.0
                    writer.writerow(["q_syn", pid, repr(float(expected_st[idx])), "0.0", repr(float(expected_sa[idx] + delta)), "0.0", "0.0"])
            with self.assertRaises(ValueError):
                he.verify_f9_gate_parity(
                    pq_path, pred_gz, frozen_policy, ["q_syn"], tol=1e-12, queries_json=q_json
                )

    def test_pre_seal_parity_detects_heaven_score_drift_and_sidecar_ranking_mismatch(self) -> None:
        qids = ["q0", "q1", "q2", "q3"]
        pages = [f"doc_page_{i:04d}" for i in range(40)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r_ok, s_ok = _make_synthetic_eval_bundle(root / "ok", qids=qids, all_pages=pages)
            res = he.verify_pre_seal_parity(
                rankings_paths=r_ok,
                sidecar_paths=s_ok,
                expected_query_count=4,
            )
            self.assertTrue(res["passed"])
            self.assertFalse(res["qrels_read"])
            self.assertEqual(set(res["sidecars_sha256"]), set(he.SIDECAR_SYSTEMS))
            for sys_name, sc_path in s_ok.items():
                self.assertEqual(
                    res["sidecars_sha256"][sys_name]["sha256"],
                    hashlib.sha256(sc_path.read_bytes()).hexdigest(),
                )
                self.assertEqual(res["sidecars_sha256"][sys_name]["row_count"], 4)

            # HEAVEN score drift > 1e-4 must fail (strict=False -> passed=False; strict=True -> ValueError).
            r_drift, s_drift = _make_synthetic_eval_bundle(
                root / "drift", qids=qids, all_pages=pages, heaven_score_drift=5e-4
            )
            drift_res = he.verify_pre_seal_parity(
                rankings_paths=r_drift,
                sidecar_paths=s_drift,
                expected_query_count=4,
                strict=False,
            )
            self.assertFalse(drift_res["passed"])
            self.assertGreater(drift_res["heaven_online_vs_batch"]["max_abs_top20_score_diff"], 1e-4)
            with self.assertRaises(ValueError):
                he.verify_pre_seal_parity(
                    rankings_paths=r_drift,
                    sidecar_paths=s_drift,
                    expected_query_count=4,
                    strict=True,
                )

            # Sidecar vs ranking JSONL mismatch must ALWAYS raise ValueError.
            r_mis, s_mis = _make_synthetic_eval_bundle(
                root / "mis", qids=qids, all_pages=pages, sidecar_rank_mismatch=True
            )
            with self.assertRaises(ValueError):
                he.verify_pre_seal_parity(
                    rankings_paths=r_mis,
                    sidecar_paths=s_mis,
                    expected_query_count=4,
                    strict=False,
                )

            # Non-live replay containing `"latency_ms": null` must raise ValueError.
            r_lat, s_lat = _make_synthetic_eval_bundle(
                root / "lat", qids=qids, all_pages=pages, replay_include_latency=True
            )
            with self.assertRaises(ValueError):
                he.verify_pre_seal_parity(
                    rankings_paths=r_lat,
                    sidecar_paths=s_lat,
                    expected_query_count=4,
                    strict=False,
                )

    def test_seal_all_sets_timing_null_on_replays_and_consistent_usd_per_1000_on_live(self) -> None:
        script_path = REPO_ROOT / "scripts" / "external_test172.py"
        bundle_dir = (
            REPO_ROOT
            / "results"
            / "m2.8"
            / "RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01"
            / "bundle"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cohort_path = tmp_dir / "cohort.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "prepare",
                    "--bundle",
                    str(bundle_dir),
                    "--page-manifest",
                    str(PAGE_HASHES_CSV),
                    "--out",
                    str(cohort_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cohort = json.loads(cohort_path.read_bytes().decode("utf-8"))
            qids = list(cohort["queries"].keys())
            all_pages = [p["page_id"] for p in cohort["pages"]]

            rankings_paths, _ = _make_synthetic_eval_bundle(tmp_dir, qids=qids, all_pages=all_pages)
            seal_dir = tmp_dir / "seals"
            seal_paths = he.seal_all_systems(
                cohort_path,
                rankings_paths,
                seal_dir,
                script_path=script_path,
            )
            self.assertEqual(set(seal_paths), set(he.SYSTEM_SPECS))

            for sys_name, spec in he.SYSTEM_SPECS.items():
                receipt = json.loads(seal_paths[sys_name].read_bytes().decode("utf-8"))
                self.assertEqual(receipt["query_count"], 172)
                self.assertEqual(receipt["ranking_scope"], "full_corpus")
                if not spec["has_live_latency"]:
                    self.assertIsNone(receipt["timing"])
                else:
                    timing = receipt["timing"]
                    self.assertIsInstance(timing, dict)
                    self.assertEqual(timing["device"], "NVIDIA L4")
                    self.assertEqual(timing["scope"], "online_retrieval")
                    expected_usd = timing["mean_ms"] * hc.L4_RATE_USD_PER_S
                    self.assertLessEqual(
                        abs(timing["estimated_gpu_usd_per_1000"] - expected_usd), 1e-12
                    )

            # Stepped latency fixture (>= 100 ms jump at 95th percentile) must match statistics.quantiles to <= 1e-12.
            stepped_latencies = [100.0] * 163 + [250.0] * 9
            f9_rows = he._load_jsonl(rankings_paths["f9-live"], "f9-live")
            for row, lat in zip(f9_rows, stepped_latencies, strict=True):
                row["latency_ms"] = lat
            _write_jsonl_lf(rankings_paths["f9-live"], f9_rows)

            stepped_seals = he.seal_all_systems(
                cohort_path,
                rankings_paths,
                tmp_dir / "seals_stepped",
                script_path=script_path,
            )
            stepped_receipt = json.loads(stepped_seals["f9-live"].read_bytes().decode("utf-8"))
            stepped_timing = stepped_receipt["timing"]
            expected_stats = he._compute_live_timing_stats(stepped_latencies)
            self.assertLessEqual(abs(stepped_timing["mean_ms"] - expected_stats["mean_ms"]), 1e-12)
            self.assertLessEqual(abs(stepped_timing["p50_ms"] - expected_stats["p50_ms"]), 1e-12)
            self.assertLessEqual(abs(stepped_timing["p95_ms"] - expected_stats["p95_ms"]), 1e-12)
            self.assertLessEqual(
                abs(stepped_timing["estimated_gpu_usd_per_1000"] - expected_stats["mean_ms"] * hc.L4_RATE_USD_PER_S),
                1e-12,
            )

    def test_score_all_refuses_uncommitted_seal_or_tampered_sidecar_before_opening_qrels(self) -> None:
        qids = ["q0", "q1", "q2", "q3"]
        pages = [f"doc_page_{i:04d}" for i in range(40)]

        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            repo_dir.mkdir()
            subprocess.run(["git", "init"], cwd=repo_dir, capture_output=True, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo_dir,
                capture_output=True,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test User"],
                cwd=repo_dir,
                capture_output=True,
                check=True,
            )

            cache_dir = Path(tmp) / "cache_root"
            ev_dir = repo_dir / "evidence"
            ev_dir.mkdir(parents=True, exist_ok=True)
            rankings_paths, sidecar_paths = _make_synthetic_eval_bundle(
                cache_dir.parent, qids=qids, all_pages=pages
            )
            # `_make_synthetic_eval_bundle(root)` places files under `root / "cache"`.
            actual_cache = cache_dir.parent / "cache"

            parity = he.verify_pre_seal_parity(
                rankings_paths=rankings_paths,
                sidecar_paths=sidecar_paths,
                expected_query_count=4,
            )
            parity_path = ev_dir / "pre-seal-parity.json"
            hc._atomic_write_json(parity_path, parity)

            seal_paths: dict[str, Path] = {}
            for sys_name, spec in he.SYSTEM_SPECS.items():
                s_path = ev_dir / spec["seal_filename"]
                seal_payload = {
                    "method": spec["method"],
                    "ranking_scope": "full_corpus",
                    "cohort_sha256": "0" * 64,
                    "rankings_sha256": hashlib.sha256(rankings_paths[sys_name].read_bytes()).hexdigest(),
                    "query_count": 4,
                    "timing": {"mean_ms": 100.0} if spec["has_live_latency"] else None,
                    "sealed_at_utc": "2026-12-01T00:00:00+00:00",
                }
                hc._atomic_write_json(s_path, seal_payload)
                seal_paths[sys_name] = s_path

            # Commit parity + 5 seals, leaving `static-qwen4b-replay-lam08-seal.json` uncommitted.
            commit_files = [str(parity_path.relative_to(repo_dir))] + [
                str(p.relative_to(repo_dir))
                for s, p in seal_paths.items()
                if s != "static-qwen4b-replay-lam08"
            ]
            subprocess.run(["git", "add", *commit_files], cwd=repo_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "partial seals"], cwd=repo_dir, check=True, capture_output=True)

            # Non-existent sentinel qrels file + spy on open_sealed_qrels & subprocess.run.
            sentinel_qrels = Path(tmp) / "DO_NOT_OPEN_qrels.json"
            sentinel_manifest = Path(tmp) / "DO_NOT_OPEN_pages.csv"
            with (
                mock.patch.object(he, "open_sealed_qrels", side_effect=AssertionError("qrels opened early")) as mock_qrels,
                mock.patch.object(he.subprocess, "run", wraps=he.subprocess.run) as spy_run,
            ):
                with self.assertRaises(ValueError):
                    he.score_all_systems(
                        repo_root=repo_dir,
                        cache_dir=actual_cache,
                        evidence_dir=ev_dir,
                        qrels_path=sentinel_qrels,
                        page_manifest_path=sentinel_manifest,
                        script_path=REPO_ROOT / "scripts" / "external_test172.py",
                        require_committed=True,
                    )
                mock_qrels.assert_not_called()
                for call in spy_run.call_args_list:
                    cmd = call.args[0]
                    self.assertNotIn("score", cmd)

            # Now commit the 6th seal, then tamper 1 byte in an untracked sidecar -> must STILL refuse BEFORE opening qrels!
            subprocess.run(
                ["git", "add", str(seal_paths["static-qwen4b-replay-lam08"].relative_to(repo_dir))],
                cwd=repo_dir,
                check=True,
                capture_output=True,
            )
            subprocess.run(["git", "commit", "-m", "all seals"], cwd=repo_dir, check=True, capture_output=True)

            orig_sidecar_bytes = sidecar_paths["f9-live"].read_bytes()
            with sidecar_paths["f9-live"].open("ab") as fh:
                fh.write(b" ")

            with (
                mock.patch.object(he, "open_sealed_qrels", side_effect=AssertionError("qrels opened early")) as mock_qrels,
                mock.patch.object(he.subprocess, "run", wraps=he.subprocess.run) as spy_run,
            ):
                with self.assertRaises(ValueError):
                    he.score_all_systems(
                        repo_root=repo_dir,
                        cache_dir=actual_cache,
                        evidence_dir=ev_dir,
                        qrels_path=sentinel_qrels,
                        page_manifest_path=sentinel_manifest,
                        script_path=REPO_ROOT / "scripts" / "external_test172.py",
                        require_committed=True,
                    )
                mock_qrels.assert_not_called()
                for call in spy_run.call_args_list:
                    cmd = call.args[0]
                    self.assertNotIn("score", cmd)

            # Restore untampered sidecar, then commit stale parity["rankings_sha256"] -> must reject BEFORE opening qrels!
            sidecar_paths["f9-live"].write_bytes(orig_sidecar_bytes)
            stale_parity = json.loads(parity_path.read_bytes().decode("utf-8"))
            stale_parity["rankings_sha256"]["f9-live"]["sha256"] = "f" * 64
            hc._atomic_write_json(parity_path, stale_parity)
            subprocess.run(["git", "add", str(parity_path.relative_to(repo_dir))], cwd=repo_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "stale parity rankings hash"], cwd=repo_dir, check=True, capture_output=True)

            with (
                mock.patch.object(he, "open_sealed_qrels", side_effect=AssertionError("qrels opened early")) as mock_qrels,
                mock.patch.object(he.subprocess, "run", wraps=he.subprocess.run) as spy_run,
            ):
                with self.assertRaisesRegex(ValueError, "Transitive rankings_sha256 mismatch"):
                    he.score_all_systems(
                        repo_root=repo_dir,
                        cache_dir=actual_cache,
                        evidence_dir=ev_dir,
                        qrels_path=sentinel_qrels,
                        page_manifest_path=sentinel_manifest,
                        script_path=REPO_ROOT / "scripts" / "external_test172.py",
                        require_committed=True,
                    )
                mock_qrels.assert_not_called()
                for call in spy_run.call_args_list:
                    cmd = call.args[0]
                    self.assertNotIn("score", cmd)

            # Restore clean parity and test live-seal timing mismatch rejection BEFORE score/qrels.
            hc._atomic_write_json(parity_path, parity)
            cohort_obj = {
                "dataset": "vidoseek",
                "split": "TEST-172",
                "queries": {qid: f"Question {qid}?" for qid in qids},
                "pages": [
                    {
                        "page_id": pid,
                        "document_id": "docA" if idx < 20 else "docB",
                        "page_number": (idx % 20) + 1,
                    }
                    for idx, pid in enumerate(pages)
                ],
            }
            cohort_path = actual_cache / "cohort.json"
            cohort_bytes = (json.dumps(cohort_obj, indent=2) + "\n").encode("utf-8")
            cohort_path.write_bytes(cohort_bytes)
            cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()

            page_csv_text = "page_id,document_id,page_number\n" + "\n".join(
                f"{p['page_id']},{p['document_id']},{p['page_number']}" for p in cohort_obj["pages"]
            ) + "\n"
            manifest_path = Path(tmp) / "page_hashes.csv"
            manifest_bytes = page_csv_text.encode("utf-8")
            manifest_path.write_bytes(manifest_bytes)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

            synth_qrels = {
                "q0": {pages[0]: 1.0},
                "q1": {pages[1]: 1.0},
                "q2": {pages[2]: 1.0},
                "q3": {pages[25]: 1.0},
            }
            qrels_file = Path(tmp) / "synth_qrels.json"
            qrels_bytes = json.dumps(synth_qrels).encode("utf-8")
            qrels_file.write_bytes(qrels_bytes)
            qrels_sha = hashlib.sha256(qrels_bytes).hexdigest()

            # Commit mismatched live seal timing (bad p95_ms) -> must fail BEFORE external score or qrels!
            for sys_name, spec in he.SYSTEM_SPECS.items():
                r_rows = he._load_jsonl(rankings_paths[sys_name], sys_name)
                timing_obj = None
                if spec["has_live_latency"]:
                    lats = [float(r["latency_ms"]) for r in r_rows]
                    m_ms = mean(lats)
                    gpu_s = sum(lats) / 1000.0
                    p95_val = quantiles(lats, n=100, method="inclusive")[94]
                    if sys_name == "f9-live":
                        p95_val += 5.0
                    timing_obj = {
                        "device": "NVIDIA L4",
                        "scope": "online_retrieval",
                        "mean_ms": m_ms,
                        "p50_ms": median(lats),
                        "p95_ms": p95_val,
                        "gpu_seconds": gpu_s,
                        "usd_per_gpu_second": hc.L4_RATE_USD_PER_S,
                        "estimated_gpu_usd_per_1000": gpu_s * hc.L4_RATE_USD_PER_S * 1000.0 / len(lats),
                    }
                seal_payload = {
                    "method": spec["method"],
                    "ranking_scope": "full_corpus",
                    "cohort_sha256": cohort_sha,
                    "rankings_sha256": hashlib.sha256(rankings_paths[sys_name].read_bytes()).hexdigest(),
                    "query_count": 4,
                    "timing": timing_obj,
                    "sealed_at_utc": "2026-12-01T00:00:00+00:00",
                }
                hc._atomic_write_json(seal_paths[sys_name], seal_payload)
            subprocess.run(["git", "add", "evidence"], cwd=repo_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "bad p95 timing"], cwd=repo_dir, check=True, capture_output=True)

            with (
                mock.patch.dict(
                    hc.FROZEN_INPUT_SHA256,
                    {
                        "cohort.json": cohort_sha,
                        "page_hashes.csv": manifest_sha,
                        "qrels_test_sealed.json": qrels_sha,
                    },
                ),
                mock.patch.object(he, "open_sealed_qrels", side_effect=AssertionError("qrels opened early")) as mock_qrels,
                mock.patch.object(he.subprocess, "run", wraps=he.subprocess.run) as spy_run,
            ):
                with self.assertRaisesRegex(ValueError, "Live seal timing parity mismatch"):
                    he.score_all_systems(
                        repo_root=repo_dir,
                        cache_dir=actual_cache,
                        evidence_dir=ev_dir,
                        qrels_path=qrels_file,
                        page_manifest_path=manifest_path,
                        script_path=REPO_ROOT / "scripts" / "external_test172.py",
                        require_committed=True,
                    )
                mock_qrels.assert_not_called()
                for call in spy_run.call_args_list:
                    cmd = call.args[0]
                    self.assertNotIn("score", cmd)

            # Re-write committed seals with real cohort_sha + statistics.quantiles timing matching rankings, then commit.
            for sys_name, spec in he.SYSTEM_SPECS.items():
                r_rows = he._load_jsonl(rankings_paths[sys_name], sys_name)
                timing_obj = None
                if spec["has_live_latency"]:
                    lats = [float(r["latency_ms"]) for r in r_rows]
                    m_ms = mean(lats)
                    gpu_s = sum(lats) / 1000.0
                    timing_obj = {
                        "device": "NVIDIA L4",
                        "scope": "online_retrieval",
                        "mean_ms": m_ms,
                        "p50_ms": median(lats),
                        "p95_ms": quantiles(lats, n=100, method="inclusive")[94],
                        "gpu_seconds": gpu_s,
                        "usd_per_gpu_second": hc.L4_RATE_USD_PER_S,
                        "estimated_gpu_usd_per_1000": gpu_s * hc.L4_RATE_USD_PER_S * 1000.0 / len(lats),
                    }
                seal_payload = {
                    "method": spec["method"],
                    "ranking_scope": "full_corpus",
                    "cohort_sha256": cohort_sha,
                    "rankings_sha256": hashlib.sha256(rankings_paths[sys_name].read_bytes()).hexdigest(),
                    "query_count": 4,
                    "timing": timing_obj,
                    "sealed_at_utc": "2026-12-01T00:00:00+00:00",
                }
                hc._atomic_write_json(seal_paths[sys_name], seal_payload)
            subprocess.run(["git", "add", "evidence"], cwd=repo_dir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "sync seals for synth score"], cwd=repo_dir, check=True, capture_output=True)

            fake_ext = Path(tmp) / "fake_ext.py"
            fake_ext.write_text(
                "\n".join(
                    [
                        "import argparse, json, sys",
                        "from pathlib import Path",
                        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})",
                        "from qpaf.jev.evaluation import _metrics",
                        "p = argparse.ArgumentParser()",
                        "sub = p.add_subparsers(dest='cmd', required=True)",
                        "sc = sub.add_parser('score')",
                        "for a in ('--cohort', '--rankings', '--seal', '--qrels', '--out'): sc.add_argument(a, required=True, type=Path)",
                        "args = p.parse_args()",
                        "seal = json.loads(args.seal.read_bytes())",
                        "qrels = json.loads(args.qrels.read_bytes())",
                        "rows = [json.loads(l) for l in args.rankings.read_text(encoding='utf-8').splitlines() if l.strip()]",
                        "pq = {r['query_id']: {m: _metrics(r['page_ids'], qrels[r['query_id']], k)[m] for k, m in ((1,'recall@1'),(3,'recall@3'),(10,'ndcg@10'))} for r in rows}",
                        "out = dict(seal); out.update(qrels_sha256=" + repr(qrels_sha) + ", mean={m: sum(pq[q][m] for q in pq)/len(pq) for m in next(iter(pq.values()))}, per_query=pq)",
                        "args.out.write_text(json.dumps(out, indent=2) + '\\n', encoding='utf-8')",
                    ]
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.dict(
                    hc.FROZEN_INPUT_SHA256,
                    {
                        "cohort.json": cohort_sha,
                        "page_hashes.csv": manifest_sha,
                        "qrels_test_sealed.json": qrels_sha,
                    },
                ),
                mock.patch.object(he, "open_sealed_qrels", return_value=synth_qrels),
            ):
                results = he.score_all_systems(
                    repo_root=repo_dir,
                    cache_dir=actual_cache,
                    evidence_dir=ev_dir,
                    qrels_path=qrels_file,
                    page_manifest_path=manifest_path,
                    script_path=fake_ext,
                    require_committed=True,
                )

            self.assertTrue(results["post_hoc"])
            self.assertEqual(results["qrels_sha256"], qrels_sha)
            self.assertEqual(set(results["bootstrap_inputs"]["per_query_metrics"]), set(he.SYSTEM_SPECS))
            self.assertEqual(set(results["bootstrap_inputs"]["per_query_live_ms"]), set(he.LIVE_SYSTEMS))
            for non_live in he.NON_LIVE_SYSTEMS:
                self.assertIsNone(results["systems"][non_live]["live_latency_ms"])
                self.assertIsNone(results["systems"][non_live]["timing"])
            self.assertEqual(
                results["latency_contrasts"]["f9_live_minus_static_qwen4b_live"]["comparison_scope"],
                "within_container_abba_86_86",
            )
            self.assertEqual(
                results["latency_contrasts"]["f9_live_minus_heaven_online"]["comparison_scope"],
                "cross_container_query_paired_same_sku_l4",
            )
            # Recompute bootstrap CI from self-contained bootstrap_inputs <= 1e-12.
            bi = results["bootstrap_inputs"]
            recomp = hc.paired_cluster_bootstrap(
                {q: bi["per_query_metrics"]["f9-live"][q]["ndcg@10"] for q in qids},
                {q: bi["per_query_metrics"]["heaven-online"][q]["ndcg@10"] for q in qids},
                bi["clusters"],
                draws=hc.BOOTSTRAP_DRAWS,
                seed=hc.BOOTSTRAP_SEED,
            )
            stored = results["quality_contrasts"]["f9_live_minus_heaven_online"]["metrics"]["ndcg@10"]
            self.assertLessEqual(abs(recomp["mean"] - stored["mean"]), 1e-12)
            self.assertLessEqual(abs(recomp["ci95_low"] - stored["ci95_low"]), 1e-12)
            self.assertLessEqual(abs(recomp["ci95_high"] - stored["ci95_high"]), 1e-12)

            # Create-once refusal on re-run.
            with self.assertRaises(FileExistsError):
                he.score_all_systems(
                    repo_root=repo_dir,
                    cache_dir=actual_cache,
                    evidence_dir=ev_dir,
                    qrels_path=qrels_file,
                    page_manifest_path=manifest_path,
                    script_path=fake_ext,
                    require_committed=True,
                )

    def test_supplementary_coverage_computes_recall20_and_m28_pool_recall_from_sidecars(self) -> None:
        # Synthetic 2-query qrels checking Recall@20 and all 8 candidate pool recalls.
        qrels = {
            "q1": {"p1": 1.0, "p2": 1.0, "p25": 1.0, "p150": 1.0},  # 4 positives
            "q2": {"p3": 1.0, "p20": 1.0},  # 2 positives
        }
        top20_a = [f"p{i}" for i in range(1, 21)]
        rankings_by_sys = {
            "heaven-online": {"q1": top20_a, "q2": top20_a},
            "heaven-batch": {"q1": top20_a, "q2": top20_a},
            "f9-live": {"q1": top20_a, "q2": top20_a},
            "static-qwen4b-live": {"q1": top20_a, "q2": top20_a},
            "f9-replay-lam08": {"q1": top20_a, "q2": top20_a},
            "static-qwen4b-replay-lam08": {"q1": top20_a, "q2": top20_a},
        }
        sidecars_by_sys = {
            "heaven-online": {
                "q1": {
                    "stage1_top200_page_ids": [f"p{i}" for i in range(1, 160)],
                    "stage2_top50_page_ids": [f"p{i}" for i in range(1, 30)],
                },
                "q2": {
                    "stage1_top200_page_ids": [f"p{i}" for i in range(1, 101)],
                    "stage2_top50_page_ids": [f"p{i}" for i in range(1, 26)],
                },
            },
            "heaven-batch": {
                "q1": {
                    "stage1_top200_page_ids": [f"p{i}" for i in range(1, 160)],
                    "stage2_top50_page_ids": [f"p{i}" for i in range(1, 30)],
                },
                "q2": {
                    "stage1_top200_page_ids": [f"p{i}" for i in range(1, 101)],
                    "stage2_top50_page_ids": [f"p{i}" for i in range(1, 26)],
                },
            },
            "f9-live": {
                "q1": {
                    "candidate_pool_page_ids": [f"p{i}" for i in range(1, 30)],  # has p1, p2, p25 -> 3/4
                    "stage1_top20_ids": top20_a,  # 2/4
                },
                "q2": {
                    "candidate_pool_page_ids": [f"p{i}" for i in range(1, 21)],  # 2/2
                    "stage1_top20_ids": top20_a,  # 2/2
                },
            },
            "static-qwen4b-live": {
                "q1": {
                    "candidate_pool_page_ids": [f"p{i}" for i in range(1, 155)],  # 4/4
                    "stage1_top20_ids": [f"p{i}" for i in range(5, 25)],  # misses p1, p2, p25, p150 -> 0/4
                },
                "q2": {
                    "candidate_pool_page_ids": [f"p{i}" for i in range(1, 50)],  # 2/2
                    "stage1_top20_ids": top20_a,  # 2/2
                },
            },
        }
        cov = he.compute_supplementary_coverage(rankings_by_sys, sidecars_by_sys, qrels)
        # q1 recall@20 = 2/4 = 0.5, q2 recall@20 = 2/2 = 1.0 -> mean 0.75
        self.assertAlmostEqual(cov["recall@20"]["heaven-online"]["mean"], 0.75, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["heaven_online_stage1_top200"]["mean_recall"], 1.0, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["heaven_online_stage2_top50"]["mean_recall"], (0.75 + 1.0) / 2.0, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["f9_m28_pool"]["mean_recall"], (0.75 + 1.0) / 2.0, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["f9_m28_pool"]["mean_pool_size"], (29 + 20) / 2.0, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["static_m28_pool"]["mean_recall"], 1.0, places=12)
        self.assertAlmostEqual(cov["candidate_pools"]["static_stage1_top20"]["mean_recall"], 0.5, places=12)

        # Verify build_pilot_report READY vs BLOCKED gate.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pilot_heaven = tmp_dir / "pilot-heaven.json"
            pilot_f9 = tmp_dir / "pilot-f9.json"
            ledger_path = tmp_dir / "budget-ledger.json"
            out_ready = tmp_dir / "pilot-ready.json"
            out_blocked = tmp_dir / "pilot-blocked.json"

            pilot_heaven.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "page_mapping": {
                            "passed": True,
                            "page_count": 5385,
                            "document_count": 292,
                            "collisions": 0,
                            "roundtrip_errors": 0,
                            "missing_images": 0,
                            "extra_images": 0,
                        },
                        "naive_concat": {"verified": True, "name_errors": 0, "invocations": 1},
                        "online_vs_batch": {
                            "max_abs_top20_score_diff": 1e-6,
                            "top20_exact_matches": 10,
                            "query_count": 10,
                        },
                        "batch_probe_172x256": {"peak_vram_gb": 12.5},
                        "peak_vram_gb": 14.2,
                        "pilot_metrics": {
                            "dla_pages_per_s": 25.0,
                            "assemble_pages_per_s": 40.0,
                            "vspage_dse_pages_per_s": 30.0,
                            "vspage_chunk_ratio": 0.25,
                            "dse_pages_per_s": 12.0,
                            "colqwen_pages_per_s": 8.0,
                            "batch_c1a_seconds_est": 220.0,
                            "heaven_online_ms_per_query": 650.0,
                            "index_overhead_seconds": 120.0,
                            "online_load_seconds": 180.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            pilot_f9.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "bm25_max_abs_diff": 0.0,
                        "dense_max_abs_diff": 1e-5,
                        "candidate_jaccard_min": 0.99,
                        "static_top20_overlap_min": 1.0,
                        "qpaf_top20_overlap_min": 1.0,
                        "peak_vram_gb": 17.8,
                        "pilot_metrics": {"f9_static_both_arms_ms_per_query": 1900.0},
                    }
                ),
                encoding="utf-8",
            )

            hc.load_or_init_ledger(ledger_path, cap_usd=3.50)
            hc.reserve_job(ledger_path, job_id="pilot-h", phase="pilot", timeout_seconds=300)
            hc.reconcile_job(ledger_path, job_id="pilot-h", status="completed", container_wall_seconds=100.0, local_wall_seconds=105.0)

            ready = he.build_pilot_report(pilot_heaven, pilot_f9, ledger_path, out_ready, cap_usd=3.50)
            self.assertEqual(ready["overall_status"], "READY")
            self.assertTrue(ready["overall_passed"])
            self.assertFalse(ready["qrels_read"])
            self.assertTrue(all(g["passed"] for g in ready["gates"].values()))

            # Push reconciled spend close to $3.50 -> forecast gate exceeds cap -> BLOCKED.
            hc.reserve_job(ledger_path, job_id="extra-burn", phase="pilot", timeout_seconds=15000)
            hc.reconcile_job(
                ledger_path,
                job_id="extra-burn",
                status="completed",
                container_wall_seconds=15000.0,
                local_wall_seconds=15000.0,
            )
            blocked = he.build_pilot_report(pilot_heaven, pilot_f9, ledger_path, out_blocked, cap_usd=3.50)
            self.assertEqual(blocked["overall_status"], "BLOCKED")
            self.assertFalse(blocked["overall_passed"])
            self.assertFalse(blocked["gates"]["4_escrow_forecast"]["passed"])

    def test_build_pilot_report_propagates_separate_heaven_and_f9_online_load_seconds(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pilot_heaven = tmp_dir / "pilot-heaven.json"
            pilot_f9 = tmp_dir / "pilot-f9.json"
            ledger_path = tmp_dir / "budget-ledger.json"
            out_a = tmp_dir / "pilot-a.json"
            out_b = tmp_dir / "pilot-b.json"

            pilot_heaven.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "page_mapping": {
                            "passed": True,
                            "page_count": 5385,
                            "document_count": 292,
                            "collisions": 0,
                            "roundtrip_errors": 0,
                            "missing_images": 0,
                            "extra_images": 0,
                        },
                        "naive_concat": {"verified": True, "name_errors": 0, "invocations": 1},
                        "online_vs_batch": {
                            "max_abs_top20_score_diff": 1e-6,
                            "top20_exact_matches": 10,
                            "query_count": 10,
                        },
                        "batch_probe_172x256": {"peak_vram_gb": 12.5},
                        "peak_vram_gb": 14.2,
                        "pilot_metrics": {
                            "dla_pages_per_s": 25.0,
                            "assemble_pages_per_s": 40.0,
                            "vspage_dse_pages_per_s": 30.0,
                            "vspage_chunk_ratio": 0.25,
                            "dse_pages_per_s": 12.0,
                            "colqwen_pages_per_s": 8.0,
                            "batch_c1a_seconds_est": 220.0,
                            "heaven_online_ms_per_query": 650.0,
                            "index_overhead_seconds": 120.0,
                            "online_load_seconds": 75.0,
                            "warm_cuda_load_seconds": 45.0,
                            "hf_nvme_staging_seconds": 30.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            f9_payload = {
                "qrels_read": False,
                "bm25_max_abs_diff": 0.0,
                "dense_max_abs_diff": 1e-5,
                "candidate_jaccard_min": 0.99,
                "static_top20_overlap_min": 1.0,
                "qpaf_top20_overlap_min": 1.0,
                "peak_vram_gb": 17.8,
                "pilot_metrics": {
                    "f9_static_both_arms_ms_per_query": 1900.0,
                    "online_load_seconds": 340.0,
                },
            }
            pilot_f9.write_text(json.dumps(f9_payload), encoding="utf-8")
            hc.load_or_init_ledger(ledger_path)

            rep_a = he.build_pilot_report(pilot_heaven, pilot_f9, ledger_path, out_a)
            self.assertAlmostEqual(rep_a["pilot_metrics"]["heaven_online_load_seconds"], 75.0, places=9)
            self.assertAlmostEqual(rep_a["pilot_metrics"]["warm_cuda_load_seconds"], 45.0, places=9)
            self.assertAlmostEqual(rep_a["pilot_metrics"]["hf_nvme_staging_seconds"], 30.0, places=9)
            self.assertAlmostEqual(rep_a["pilot_metrics"]["f9_online_load_seconds"], 340.0, places=9)
            jobs_a = {job["job_id"]: job for job in rep_a["forecast"]["jobs"]}
            self.assertAlmostEqual(jobs_a["c1a-heaven-batch"]["est_seconds"], 75.0 + 220.0, places=9)
            self.assertAlmostEqual(
                jobs_a["c1b-heaven-online"]["est_seconds"],
                75.0 + (hc.QUERY_COUNT * 650.0) / 1000.0,
                places=9,
            )
            self.assertAlmostEqual(
                jobs_a["c2-f9-static-online"]["est_seconds"],
                340.0 + (hc.QUERY_COUNT * 1900.0) / 1000.0,
                places=9,
            )

            # Changing pilot-f9 online_load_seconds updates ONLY c2-f9-static-online.
            f9_payload["pilot_metrics"]["online_load_seconds"] = 640.0
            pilot_f9.write_text(json.dumps(f9_payload), encoding="utf-8")
            rep_b = he.build_pilot_report(pilot_heaven, pilot_f9, ledger_path, out_b)
            jobs_b = {job["job_id"]: job for job in rep_b["forecast"]["jobs"]}
            self.assertEqual(jobs_b["c1a-heaven-batch"]["est_seconds"], jobs_a["c1a-heaven-batch"]["est_seconds"])
            self.assertEqual(jobs_b["c1b-heaven-online"]["est_seconds"], jobs_a["c1b-heaven-online"]["est_seconds"])
            self.assertAlmostEqual(
                jobs_b["c2-f9-static-online"]["est_seconds"] - jobs_a["c2-f9-static-online"]["est_seconds"],
                300.0,
                places=9,
            )


HEAVY_ML_MODULES: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "colpali_engine",
        "doclayout_yolo",
        "cv2",
        "nltk",
        "numpy",
        "pyarrow",
        "peft",
        "sentence_transformers",
        "qwen_vl_utils",
        "PIL",
        "pandas",
    }
)


def _make_modal_stub(*, is_local: bool = False) -> types.ModuleType:
    """Build a minimal `modal` module stub matching Modal 1.5.5 decorator, run, and Volume APIs."""
    stub = types.ModuleType("modal")
    stub.is_local = lambda: is_local
    stub.enable_output_calls = 0
    stub.image_envs: list[dict[str, str]] = []

    @contextlib.contextmanager
    def _enable_output():
        stub.enable_output_calls += 1
        yield

    stub.enable_output = _enable_output

    class _StubImage:
        @classmethod
        def debian_slim(cls, python_version: str = "3.11") -> "_StubImage":
            return cls()

        def apt_install(self, *packages: str, **kwargs: Any) -> "_StubImage":
            return self

        def pip_install_from_requirements(self, path: str, **kwargs: Any) -> "_StubImage":
            return self

        def pip_install(self, *packages: str, **kwargs: Any) -> "_StubImage":
            return self

        def run_commands(self, *commands: str, **kwargs: Any) -> "_StubImage":
            return self

        def env(self, mapping: dict[str, str]) -> "_StubImage":
            stub.image_envs.append(dict(mapping))
            return self

        def add_local_dir(
            self,
            local_path: str,
            remote_path: str,
            ignore: list[str] | None = None,
        ) -> "_StubImage":
            return self

        def add_local_file(self, local_path: str, remote_path: str) -> "_StubImage":
            return self

    class _StubVolume:
        @classmethod
        def from_name(cls, name: str, *, create_if_missing: bool = False) -> "_StubVolume":
            inst = cls()
            inst.name = name
            inst.read_only = False
            inst.create_if_missing = create_if_missing
            return inst

        def with_mount_options(self, *, read_only: bool = False) -> "_StubVolume":
            clone = _StubVolume()
            clone.name = self.name
            clone.read_only = read_only
            clone.create_if_missing = self.create_if_missing
            return clone

    class _StubFn:
        def __init__(self, fn: Any, app_obj: "_StubApp", kwargs: dict[str, Any]):
            self._fn = fn
            self._app = app_obj
            self.kwargs = dict(kwargs)
            self.__name__ = fn.__name__

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

        def with_options(self, **opts: Any) -> "_StubFn":
            return _StubFn(self._fn, self._app, {**self.kwargs, **opts})

        def remote(self, *args: Any, **kwargs: Any) -> Any:
            if self._app._running_app is None:
                raise RuntimeError("_StubApp is not running when remote() was called")
            self._app.remote_calls.append((self.__name__, dict(self.kwargs), args, kwargs))
            return self._app.remote_handler(self.__name__, self.kwargs, *args, **kwargs)

    class _StubApp:
        def __init__(self, name: str):
            self.name = name
            self.app_id = f"ap-stub-{name}"
            self.functions: dict[str, dict[str, Any]] = {}
            self._running_app: Any = None
            self.run_calls: int = 0
            self.remote_calls: list[tuple[str, dict[str, Any], tuple[Any, ...], dict[str, Any]]] = []
            self.remote_handler = lambda fn_name, opts, *args, **kwargs: {"container_wall_seconds": 1.5}

        def function(self, **kwargs: Any):
            def _decorator(fn):
                self.functions[fn.__name__] = kwargs
                return _StubFn(fn, self, kwargs)

            return _decorator

        @contextlib.contextmanager
        def run(self):
            if self._running_app is not None:
                raise RuntimeError("App is already running and can't be started again.")
            self.run_calls += 1
            self._running_app = object()
            try:
                yield self
            finally:
                self._running_app = None

        def local_entrypoint(self):
            def _decorator(fn):
                return fn

            return _decorator

    stub.Image = _StubImage
    stub.Volume = _StubVolume
    stub.App = _StubApp
    return stub


def _find_venv_python(start: Path) -> Path | None:
    """Locate `.venv` Python interpreter across the worktree or parent checkout."""
    for base in (start, *start.parents):
        for rel in (Path(".venv/Scripts/python.exe"), Path(".venv/bin/python")):
            cand = base / rel
            if cand.is_file():
                return cand
    return None


def _import_worker_with_stub(filename: str, *, is_local: bool = False) -> types.ModuleType:
    """Import a Modal worker module from `EVIDENCE_DIR` under a stubbed `modal` module."""
    worker_path = EVIDENCE_DIR / filename
    if not worker_path.is_file():
        raise FileNotFoundError(f"Missing Modal worker file: {worker_path}")
    mod_name = f"_test_{worker_path.stem}_{'local' if is_local else 'remote'}"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, worker_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {worker_path}")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"modal": _make_modal_stub(is_local=is_local)}):
        spec.loader.exec_module(module)
    return module


class TestModalWorkers(unittest.TestCase):
    """Task 3: Pure-stdlib/modal import isolation, HF pinning, batch sidecar parity, sharding, and retries=0."""

    WORKER_FILES: tuple[str, str] = ("modal_heaven_worker.py", "modal_f9_online_worker.py")

    def test_modal_workers_import_cleanly_under_venv_without_heavy_ml_toplevel(self) -> None:
        allowed_top = sys.stdlib_module_names | {"modal", "heaven_common"}
        for fname in self.WORKER_FILES:
            worker_src = EVIDENCE_DIR / fname
            self.assertTrue(worker_src.is_file(), f"Missing worker file: {worker_src}")
            tree = ast.parse(worker_src.read_text(encoding="utf-8"), filename=str(worker_src))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        self.assertNotIn(root_mod, HEAVY_ML_MODULES, f"Heavy ML top-level import in {fname}: {alias.name}")
                        self.assertIn(root_mod, allowed_top, f"Disallowed top-level import in {fname}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    root_mod = node.module.split(".")[0]
                    self.assertNotIn(root_mod, HEAVY_ML_MODULES, f"Heavy ML top-level import in {fname}: {node.module}")
                    self.assertIn(root_mod, allowed_top, f"Disallowed top-level import from in {fname}: {node.module}")

        heaven_mod = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        f9_mod = _import_worker_with_stub("modal_f9_online_worker.py", is_local=False)
        _import_worker_with_stub("modal_heaven_worker.py", is_local=True)
        _import_worker_with_stub("modal_f9_online_worker.py", is_local=True)

        # Verify mount isolation: HEAVEN worker never mounts /m28; F9 mounts /m26, /m28, /jev read-only.
        for fn_name, fn_cfg in heaven_mod.app.functions.items():
            vols = fn_cfg.get("volumes", {})
            self.assertNotIn("/m28", vols, f"HEAVEN function {fn_name} must never mount /m28")
            self.assertIn("/m26", vols, f"HEAVEN function {fn_name} missing /m26")
            self.assertTrue(getattr(vols["/m26"], "read_only", False))
            self.assertIn("/jev", vols, f"HEAVEN function {fn_name} missing /jev")

        for fn_name, fn_cfg in f9_mod.app.functions.items():
            vols = fn_cfg.get("volumes", {})
            for mount in ("/m26", "/m28", "/jev"):
                self.assertIn(mount, vols, f"F9 function {fn_name} missing {mount}")
                self.assertTrue(getattr(vols[mount], "read_only", False), f"F9 {fn_name} {mount} must be read_only")

        venv_python = _find_venv_python(EVIDENCE_DIR)
        if venv_python is None:
            self.skipTest("Gitignored .venv Python interpreter not present in fresh clone")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [
                str(venv_python),
                "-c",
                (
                    "import sys; "
                    f"sys.path.insert(0, {str(EVIDENCE_DIR)!r}); "
                    "import modal_heaven_worker as hw; "
                    "import modal_f9_online_worker as fw; "
                    "banned = {'torch', 'transformers', 'colpali_engine', 'doclayout_yolo', "
                    "'cv2', 'nltk', 'numpy', 'pyarrow', 'peft', 'sentence_transformers'}; "
                    "leaked = sorted(banned & set(sys.modules)); "
                    "assert not leaked, f'Heavy modules loaded at import: {leaked}'; "
                    "assert hw.plan_sharded_ranges(10, 2) == [(0, 5), (5, 10)]; "
                    "print('VENV_MODAL_WORKERS_OK')"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f".venv import failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("VENV_MODAL_WORKERS_OK", proc.stdout)

    def test_verify_hf_refs_main_pinned_rejects_mismatched_sha(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        pinned = {
            "juliozhao/DocLayout-YOLO-DocStructBench": hc.PINNED_HF_REVISIONS["juliozhao/DocLayout-YOLO-DocStructBench"],
            "MrLight/dse-qwen2-2b-mrl-v1": hc.PINNED_HF_REVISIONS["MrLight/dse-qwen2-2b-mrl-v1"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            hub_dir = Path(tmp) / "hub"
            for repo, rev in pinned.items():
                repo_dir = hub_dir / f"models--{repo.replace('/', '--')}"
                (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
                (repo_dir / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")
                snap_dir = repo_dir / "snapshots" / rev
                snap_dir.mkdir(parents=True, exist_ok=True)
                (snap_dir / "config.json").write_text("{}", encoding="utf-8")

            ok = hw.verify_hf_refs_main_pinned(hub_dir, pinned)
            self.assertTrue(ok["verified"])
            self.assertEqual(set(ok["repos"]), set(pinned))

            # Mismatched refs/main SHA must raise ValueError.
            bad_ref = hub_dir / "models--MrLight--dse-qwen2-2b-mrl-v1" / "refs" / "main"
            orig_ref = bad_ref.read_text(encoding="utf-8")
            bad_ref.write_text("0" * 40 + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                hw.verify_hf_refs_main_pinned(hub_dir, pinned)
            bad_ref.write_text(orig_ref, encoding="utf-8")

            # Missing refs/main must raise ValueError.
            bad_ref.unlink()
            with self.assertRaises(ValueError):
                hw.verify_hf_refs_main_pinned(hub_dir, pinned)
            bad_ref.write_text(orig_ref, encoding="utf-8")

            # Missing snapshot dir must raise ValueError.
            snap_to_remove = hub_dir / "models--MrLight--dse-qwen2-2b-mrl-v1" / "snapshots" / pinned["MrLight/dse-qwen2-2b-mrl-v1"]
            (snap_to_remove / "config.json").unlink()
            snap_to_remove.rmdir()
            with self.assertRaises(ValueError):
                hw.verify_hf_refs_main_pinned(hub_dir, pinned)

            # Non-40-hex revision must raise ValueError.
            with self.assertRaises(ValueError):
                hw.verify_hf_refs_main_pinned(hub_dir, {"MrLight/dse-qwen2-2b-mrl-v1": "main"})

    def test_batch_sidecar_validator_requires_exact_172_top20_match_with_batch_jsonl(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)

        ranking_rows: list[dict] = []
        sidecar_rows: list[dict] = []
        pages = [f"doc_p_{i:04d}" for i in range(60)]
        for qi in range(172):
            qid = f"q_{qi:03d}"
            top20 = pages[:20]
            scores = {pid: 1.0 - 0.01 * idx for idx, pid in enumerate(top20)}
            ranking_rows.append({"query_id": qid, "page_ids": list(top20)})
            sidecar_rows.append(
                {
                    "query_id": qid,
                    "top20_scores": dict(scores),
                    "stage1_top200_page_ids": pages[:40],
                    "stage2_top50_page_ids": pages[:25],
                }
            )

        res = hw.validate_batch_sidecar_against_rankings(
            ranking_rows, sidecar_rows, expected_query_count=172
        )
        self.assertTrue(res["verified"])
        self.assertEqual(res["query_count"], 172)
        self.assertEqual(res["exact_top20_matches"], 172)

        # Missing 1 query -> ValueError.
        with self.assertRaises(ValueError):
            hw.validate_batch_sidecar_against_rankings(
                ranking_rows[:-1], sidecar_rows[:-1], expected_query_count=172
            )

        # Swapped top-20 ranking on query 0 -> ValueError.
        bad_rank = [dict(r, page_ids=list(r["page_ids"])) for r in ranking_rows]
        bad_rank[0]["page_ids"][0], bad_rank[0]["page_ids"][1] = (
            bad_rank[0]["page_ids"][1],
            bad_rank[0]["page_ids"][0],
        )
        with self.assertRaises(ValueError):
            hw.validate_batch_sidecar_against_rankings(
                bad_rank, sidecar_rows, expected_query_count=172
            )

        # Batch ranking row containing `latency_ms` -> ValueError.
        bad_lat = [dict(r) for r in ranking_rows]
        bad_lat[0]["latency_ms"] = 100.0
        with self.assertRaises(ValueError):
            hw.validate_batch_sidecar_against_rankings(
                bad_lat, sidecar_rows, expected_query_count=172
            )

        # Query order mismatch -> ValueError.
        reordered_sc = [sidecar_rows[1], sidecar_rows[0], *sidecar_rows[2:]]
        with self.assertRaises(ValueError):
            hw.validate_batch_sidecar_against_rankings(
                ranking_rows, reordered_sc, expected_query_count=172
            )

    def test_plan_sharded_ranges_covers_5385_contiguously_without_gaps(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)

        for n_shards in (1, 2, 3, 4):
            ranges = hw.plan_sharded_ranges(5385, n_shards)
            self.assertEqual(len(ranges), n_shards)
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], 5385)
            covered: list[int] = []
            for idx, (start, stop) in enumerate(ranges):
                self.assertLess(start, stop)
                if idx > 0:
                    self.assertEqual(start, ranges[idx - 1][1])
                covered.extend(range(start, stop))
            self.assertEqual(covered, list(range(5385)))

        self.assertEqual(hw.plan_sharded_ranges(10, 3), [(0, 4), (4, 7), (7, 10)])

        for bad_args in ((0, 1), (10, 0), (3, 4), (True, 1), (10, False)):
            with self.assertRaises(ValueError):
                hw.plan_sharded_ranges(*bad_args)

    def test_worker_source_files_contain_no_qrels_paths_and_use_retries_zero(self) -> None:
        expected_functions = {
            "modal_heaven_worker.py": {
                "pilot_heaven_remote",
                "index_b1_dla_remote",
                "index_b1_dla_shard_remote",
                "index_b1_dla_merge_remote",
                "index_b2_assemble_vspage_remote",
                "index_b3_dse_shard_remote",
                "index_b3_dse_merge_remote",
                "index_b4_colqwen_shard_remote",
                "index_b4_colqwen_merge_remote",
                "run_heaven_batch_c1a_remote",
                "run_heaven_online_c1b_remote",
            },
            "modal_f9_online_worker.py": {
                "pilot_f9_online_remote",
                "run_f9_static_online_c2_remote",
            },
        }
        token_re = re.compile(r"[A-Za-z0-9_./\\-]*qrels[A-Za-z0-9_./\\-]*", re.IGNORECASE)

        for fname, req_fns in expected_functions.items():
            src_path = EVIDENCE_DIR / fname
            src_text = src_path.read_text(encoding="utf-8")

            # Any occurrence of `qrels` in worker source must be strictly the `"qrels_read"` certification key.
            matches = [m.group(0) for m in token_re.finditer(src_text)]
            disallowed = [m for m in matches if m != "qrels_read"]
            self.assertEqual(
                disallowed,
                [],
                f"{fname} contains disallowed qrels path/identifier references: {disallowed}",
            )

            tree = ast.parse(src_text, filename=str(src_path))
            found_app_fns: set[str] = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and isinstance(dec.func.value, ast.Name)
                        and dec.func.value.id == "app"
                        and dec.func.attr == "function"
                    ):
                        found_app_fns.add(node.name)
                        kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg is not None}
                        self.assertIn("gpu", kw_map, f"{fname}:{node.name} missing gpu= kwarg")
                        self.assertIsInstance(kw_map["gpu"], ast.Constant)
                        self.assertEqual(kw_map["gpu"].value, "L4", f"{fname}:{node.name} gpu must be 'L4'")
                        self.assertIn("retries", kw_map, f"{fname}:{node.name} missing retries= kwarg")
                        self.assertIsInstance(kw_map["retries"], ast.Constant)
                        self.assertEqual(kw_map["retries"].value, 0, f"{fname}:{node.name} retries must be 0")
            self.assertEqual(
                found_app_fns,
                req_fns,
                f"{fname} @app.function set mismatch: {sorted(found_app_fns)} != {sorted(req_fns)}",
            )

        f9_mod = _import_worker_with_stub("modal_f9_online_worker.py", is_local=False)
        self.assertEqual(f9_mod.PROMPT_SHA256, hc.QWEN_PROMPT_SHA256)

    def test_guarded_modal_call_respects_running_app_and_forwards_timeout_and_reconciles(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=True)
        fw = _import_worker_with_stub("modal_f9_online_worker.py", is_local=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ledger_path = tmp_dir / "budget-ledger.json"

            # 1. Direct Python invocation (app._running_app is None): enters app.run() & forwards timeout_s.
            hw.app.remote_calls.clear()
            hw.app.run_calls = 0
            hw.app._running_app = None
            hw.app.remote_handler = lambda name, opts, payload: {"container_wall_seconds": 12.5}
            res1 = hw._run_guarded_modal_call(
                ledger_path=ledger_path,
                job_id="job-standalone",
                phase="pilot",
                timeout_s=1777,
                notes="standalone",
                remote_fn=hw.pilot_heaven_remote,
                payload={"x": 1},
            )
            self.assertEqual(res1["container_wall_seconds"], 12.5)
            self.assertEqual(hw.app.run_calls, 1)
            self.assertEqual(len(hw.app.remote_calls), 1)
            _, opts1, _, _ = hw.app.remote_calls[0]
            self.assertEqual(opts1["timeout"], 1777)
            self.assertEqual(opts1["gpu"], "L4")
            self.assertEqual(opts1["retries"], 0)

            # 2. Already running inside `modal run` (app._running_app active): MUST NOT call app.run().
            hw.app.remote_calls.clear()
            hw.app.run_calls = 0
            hw.app._running_app = object()
            try:
                res2 = hw._run_guarded_modal_call(
                    ledger_path=ledger_path,
                    job_id="job-inside-modal-run",
                    phase="B3",
                    timeout_s=2345,
                    notes="nested under modal run",
                    remote_fn=hw.index_b3_dse_merge_remote,
                    payload={"x": 2},
                )
                self.assertEqual(res2["container_wall_seconds"], 12.5)
                self.assertEqual(hw.app.run_calls, 0)
                _, opts2, _, _ = hw.app.remote_calls[0]
                self.assertEqual(opts2["timeout"], 2345)
            finally:
                hw.app._running_app = None

            # 3. Exception during active `modal run` reconciles timeout_or_cancelled with full reserved timeout.
            fw.app.remote_calls.clear()
            fw.app.run_calls = 0
            fw.app._running_app = object()

            def _boom(name, opts, payload):
                raise ValueError("boom_inside_container")

            fw.app.remote_handler = _boom
            try:
                with self.assertRaisesRegex(ValueError, "boom_inside_container"):
                    fw._run_guarded_modal_call(
                        ledger_path=ledger_path,
                        job_id="job-f9-fail",
                        phase="pilot",
                        timeout_s=900,
                        notes="fail test",
                        remote_fn=fw.pilot_f9_online_remote,
                        payload={"x": 3},
                    )
                self.assertEqual(fw.app.run_calls, 0)
                _, opts3, _, _ = fw.app.remote_calls[0]
                self.assertEqual(opts3["timeout"], 900)
            finally:
                fw.app._running_app = None

            summary = hc.load_or_init_ledger(ledger_path)
            by_id = {e["job_id"]: e for e in summary["entries"]}
            self.assertEqual(by_id["job-standalone"]["status"], "completed")
            self.assertEqual(by_id["job-inside-modal-run"]["status"], "completed")
            self.assertEqual(by_id["job-f9-fail"]["status"], "timeout_or_cancelled")
            self.assertAlmostEqual(
                by_id["job-f9-fail"]["billed_gpu_seconds"],
                900.0 + hc.OVERHEAD_BUFFER_SECONDS,
                places=6,
            )

            # 4. End-to-end `run_heaven_mode` forwards `timeout_s` to shards and defaults merge timeout <= 600s (420s),
            # while honoring an explicit `merge_timeout_s` override.
            cache_dir = tmp_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cohort_obj = {
                "queries": {"q0": "hello"},
                "pages": [{"page_id": f"doc0_page_{i:04d}", "document_id": "doc0", "page_number": i} for i in range(1, 6)],
            }
            cohort_bytes = json.dumps(cohort_obj).encode("utf-8")
            (cache_dir / "cohort.json").write_bytes(cohort_bytes)
            (cache_dir / "heaven-queries.json").write_text(
                json.dumps([{"id": "q0", "query": "hello", "doc_ids": []}]), encoding="utf-8"
            )
            policy_path = tmp_dir / "policy.json"
            policy_path.write_text(
                json.dumps({"qrels_read": False, "pilot": {"documents": {"document_ids": ["doc0"]}, "queries": []}}),
                encoding="utf-8",
            )
            hw.app.remote_calls.clear()
            hw.app._running_app = object()
            hw.app.remote_handler = lambda name, opts, payload: {"container_wall_seconds": 3.0}
            try:
                with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                    hw.run_heaven_mode(
                        mode="index-b3",
                        policy_path=policy_path,
                        ledger_path=ledger_path,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / "b3.json",
                        num_shards=2,
                        timeout_s=2400,
                    )
                    shard_calls = [c for c in hw.app.remote_calls if c[0] == "index_b3_dse_shard_remote"]
                    merge_calls = [c for c in hw.app.remote_calls if c[0] == "index_b3_dse_merge_remote"]
                    self.assertEqual(len(shard_calls), 2)
                    self.assertTrue(all(c[1]["timeout"] == 2400 for c in shard_calls))
                    self.assertEqual(len(merge_calls), 1)
                    self.assertEqual(merge_calls[0][1]["timeout"], 420)

                    hw.app.remote_calls.clear()
                    hw.run_heaven_mode(
                        mode="index-b3",
                        policy_path=policy_path,
                        ledger_path=ledger_path,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / "b3_override.json",
                        num_shards=2,
                        timeout_s=2400,
                        merge_timeout_s=555,
                    )
                    override_merge = [c for c in hw.app.remote_calls if c[0] == "index_b3_dse_merge_remote"]
                    self.assertEqual(len(override_merge), 1)
                    self.assertEqual(override_merge[0][1]["timeout"], 555)
            finally:
                hw.app._running_app = None

    def test_hf_offline_before_import_and_assemble_cls0_branch_classification(self) -> None:
        # 1. Both image builders bake offline HF env vars into `.env(...)`.
        heaven_stub = _make_modal_stub(is_local=True)
        with mock.patch.dict(sys.modules, {"modal": heaven_stub}):
            spec_h = importlib.util.spec_from_file_location("_test_hw_env", EVIDENCE_DIR / "modal_heaven_worker.py")
            hw = importlib.util.module_from_spec(spec_h)
            spec_h.loader.exec_module(hw)
        self.assertTrue(
            any(
                env.get("HF_HUB_OFFLINE") == "1" and env.get("TRANSFORMERS_OFFLINE") == "1"
                for env in heaven_stub.image_envs
            )
        )

        f9_stub = _make_modal_stub(is_local=True)
        with mock.patch.dict(sys.modules, {"modal": f9_stub}):
            spec_f = importlib.util.spec_from_file_location("_test_fw_env", EVIDENCE_DIR / "modal_f9_online_worker.py")
            fw = importlib.util.module_from_spec(spec_f)
            spec_f.loader.exec_module(fw)
        self.assertTrue(
            any(
                env.get("HF_HUB_OFFLINE") == "1" and env.get("TRANSFORMERS_OFFLINE") == "1"
                for env in f9_stub.image_envs
            )
        )

        # 2. Parent HEAVEN worker hydrates strictly via child subprocess without importing huggingface_hub in parent.
        with tempfile.TemporaryDirectory() as tmp:
            hub_dir = Path(tmp) / "hub"
            mnt_link = Path(tmp) / "mnt_cache"
            pinned = {r: hc.PINNED_HF_REVISIONS[r] for r in hw.HEAVEN_HF_REPOS}

            def _fake_subproc(cmd, env=None, check=False):
                self.assertEqual(env.get("HF_HUB_OFFLINE"), "0")
                self.assertEqual(env.get("TRANSFORMERS_OFFLINE"), "0")
                for repo, rev in pinned.items():
                    rdir = hub_dir / f"models--{repo.replace('/', '--')}"
                    (rdir / "refs").mkdir(parents=True, exist_ok=True)
                    (rdir / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")
                    sdir = rdir / "snapshots" / rev
                    sdir.mkdir(parents=True, exist_ok=True)
                    (sdir / "config.json").write_text("{}", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            old_hf_mod = sys.modules.pop("huggingface_hub", None)
            try:
                with (
                    mock.patch.object(hw, "JEV_HF_HOME", str(Path(tmp))),
                    mock.patch.object(hw, "JEV_HF_HUB", str(hub_dir)),
                    mock.patch.object(hw, "_ensure_transformers_cache_symlink", lambda: mnt_link.mkdir(exist_ok=True)),
                    mock.patch.object(hw.subprocess, "run", side_effect=_fake_subproc),
                    mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}, clear=False),
                ):
                    verified = hw._hydrate_and_pin_hf_repos(hydrate=True)
                    self.assertTrue(verified["verified"])
                    self.assertNotIn("huggingface_hub", sys.modules)
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                    self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
            finally:
                if old_hf_mod is not None:
                    sys.modules["huggingface_hub"] = old_hf_mod

        # 3. F9 `_load_models_and_gate` calls `_enforce_hf_offline_env()` BEFORE any HF library import.
        fw_tree = ast.parse((EVIDENCE_DIR / "modal_f9_online_worker.py").read_text(encoding="utf-8"))
        load_fn = next(
            node for node in ast.walk(fw_tree) if isinstance(node, ast.FunctionDef) and node.name == "_load_models_and_gate"
        )
        enforce_line = min(
            node.lineno
            for node in ast.walk(load_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_enforce_hf_offline_env"
        )
        first_hf_import_line = min(
            node.lineno
            for node in ast.walk(load_fn)
            if (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.split(".")[0]
                in {"colpali_engine", "huggingface_hub", "peft", "sentence_transformers", "transformers"}
            )
            or (
                isinstance(node, ast.Import)
                and any(
                    a.name.split(".")[0]
                    in {"colpali_engine", "huggingface_hub", "peft", "sentence_transformers", "transformers"}
                    for a in node.names
                )
            )
        )
        self.assertLess(enforce_line, first_hf_import_line)

        # 4. Assemble branch classifier counts cls == 0 ('title' in Assemble.CLASS_NAMES), NOT cls == 10.
        docs = {
            "doc_cls0": ["doc_cls0_1.png", "doc_cls0_2.png", "doc_cls0_3.png", "doc_cls0_4.png", "doc_cls0_5.png"],
            "doc_cls10": ["doc_cls10_1.png", "doc_cls10_2.png", "doc_cls10_3.png", "doc_cls10_4.png", "doc_cls10_5.png"],
        }
        layout = {
            "doc_cls0_1": {"bbox": [{"cls": 0}, {"cls": 0}, {"cls": 0}, {"cls": 0}]},
            "doc_cls0_2": {"bbox": []},
            "doc_cls0_3": {"bbox": []},
            "doc_cls0_4": {"bbox": []},
            "doc_cls0_5": {"bbox": []},
            "doc_cls10_1": {"bbox": [{"cls": 10}, {"cls": 10}, {"cls": 10}, {"cls": 10}]},
            "doc_cls10_2": {"bbox": []},
            "doc_cls10_3": {"bbox": []},
            "doc_cls10_4": {"bbox": []},
            "doc_cls10_5": {"bbox": []},
        }
        branches = hw.classify_assemble_document_branches(docs, layout)
        self.assertEqual(branches["case2_single_vspage"], 1)
        self.assertEqual(branches["case1_grid_concat"], 1)

        # 5. Verify `pilot_f9_online_remote` captures CPU load time before `_load_m26_and_m28_cpu_artifacts`.
        fw_src = (EVIDENCE_DIR / "modal_f9_online_worker.py").read_text(encoding="utf-8")
        self.assertIn("cpu_load_seconds + (time.perf_counter() - t_load0)", fw_src)
        self.assertLess(
            fw_src.index("t_cpu0 = time.perf_counter()"),
            fw_src.index("cpu_data = _load_m26_and_m28_cpu_artifacts"),
        )

    def test_heaven_image_deps_compatible_with_colpali_and_dse_dtype(self) -> None:
        hw_src = (EVIDENCE_DIR / "modal_heaven_worker.py").read_text(encoding="utf-8")
        # Upstream HEAVEN/indexing/encode/dse_encoder.py passes `dtype=torch.bfloat16` (transformers >= 4.56),
        # while colpali-engine 0.3.12 enforces `transformers<4.54.0`; 0.3.13 supports `<4.58.0`.
        self.assertIn('"transformers==4.56.2"', hw_src)
        self.assertIn('"colpali-engine==0.3.13"', hw_src)
        self.assertNotIn('"colpali-engine==0.3.12"', hw_src)
        self.assertIn("--no-deps opencv-python-headless==4.11.0.86", hw_src)

    def test_guarded_modal_call_detects_synchronicity_wrapped_running_app(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=True)
        fw = _import_worker_with_stub("modal_f9_online_worker.py", is_local=True)

        class _WrappedSyncApp:
            def __init__(self, inner_running_app: Any) -> None:
                self._sync_original_999999 = types.SimpleNamespace(_running_app=inner_running_app)
                self.run_calls = 0

            def run(self):
                self.run_calls += 1
                raise AssertionError("app.run() must not be called when _sync_original._running_app is set")

        class _PassthroughFn:
            def __init__(self) -> None:
                self.opts: dict[str, Any] = {}

            def with_options(self, **opts: Any) -> "_PassthroughFn":
                self.opts = dict(opts)
                return self

            def remote(self, payload: Any) -> dict[str, Any]:
                return {"container_wall_seconds": 4.2, "echo": payload}

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "budget-ledger.json"
            for mod, job_id in ((hw, "sync-hw"), (fw, "sync-fw")):
                wrapped_app = _WrappedSyncApp(inner_running_app=object())
                fn = _PassthroughFn()
                with mock.patch.object(mod, "app", wrapped_app):
                    res = mod._run_guarded_modal_call(
                        ledger_path=ledger_path,
                        job_id=job_id,
                        phase="pilot",
                        timeout_s=600,
                        notes="synchronicity proxy test",
                        remote_fn=fn,
                        payload={"ok": True},
                    )
                self.assertEqual(res["container_wall_seconds"], 4.2)
                self.assertEqual(wrapped_app.run_calls, 0)
                self.assertEqual(fn.opts["timeout"], 600)

    def test_hydrate_and_pin_hf_repos_writes_exact_refs_main_without_newline(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        pinned = {r: hc.PINNED_HF_REVISIONS[r] for r in hw.HEAVEN_HF_REPOS}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hub_dir = tmp_dir / "hub"
            mnt_link = tmp_dir / "mnt_cache"
            fake_pkg = tmp_dir / "fake_site" / "huggingface_hub"
            fake_pkg.mkdir(parents=True, exist_ok=True)
            (fake_pkg / "__init__.py").write_text(
                (
                    "from pathlib import Path\n"
                    "def snapshot_download(repo_id, revision, cache_dir, local_files_only=False):\n"
                    "    rdir = Path(cache_dir) / f\"models--{repo_id.replace('/', '--')}\"\n"
                    "    (rdir / 'refs').mkdir(parents=True, exist_ok=True)\n"
                    "    (rdir / 'refs' / 'main').write_text(revision + '\\n', encoding='utf-8')\n"
                    "    sdir = rdir / 'snapshots' / revision\n"
                    "    sdir.mkdir(parents=True, exist_ok=True)\n"
                    "    (sdir / 'config.json').write_text('{}', encoding='utf-8')\n"
                    "    (sdir / 'doclayout_yolo_docstructbench_imgsz1024.pt').write_bytes(b'pt')\n"
                    "    return str(sdir)\n"
                ),
                encoding="utf-8",
            )

            orig_run = subprocess.run

            def _run_with_fake_hf(cmd, env=None, check=False, **kwargs):
                child_env = dict(env or os.environ)
                prev_py = child_env.get("PYTHONPATH", "")
                child_env["PYTHONPATH"] = (
                    f"{fake_pkg.parent}{os.pathsep}{prev_py}" if prev_py else str(fake_pkg.parent)
                )
                return orig_run(cmd, env=child_env, check=check, **kwargs)

            with (
                mock.patch.object(hw, "JEV_HF_HOME", str(tmp_dir)),
                mock.patch.object(hw, "JEV_HF_HUB", str(hub_dir)),
                mock.patch.object(hw, "_ensure_transformers_cache_symlink", lambda: mnt_link.mkdir(exist_ok=True)),
                mock.patch.object(hw.subprocess, "run", side_effect=_run_with_fake_hf),
                mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}, clear=False),
            ):
                verified = hw._hydrate_and_pin_hf_repos(hydrate=True)

            self.assertTrue(verified["verified"])
            for repo, rev in pinned.items():
                ref_bytes = (hub_dir / f"models--{repo.replace('/', '--')}" / "refs" / "main").read_bytes()
                self.assertEqual(
                    ref_bytes,
                    rev.encode("utf-8"),
                    msg=f"{repo} refs/main must not contain trailing newline (huggingface_hub does not strip refs)",
                )

            venv_python = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
            if not venv_python.is_file():
                venv_python = REPO_ROOT.parent.parent / ".venv" / "Scripts" / "python.exe"
            if venv_python.is_file():
                dl_env = os.environ.copy()
                dl_env["HF_HOME"] = str(tmp_dir)
                dl_env["HF_HUB_CACHE"] = str(hub_dir)
                dl_env["HF_HUB_OFFLINE"] = "1"
                dl_env["HF_HUB_DISABLE_TELEMETRY"] = "1"
                dl_proc = orig_run(
                    [
                        str(venv_python),
                        "-c",
                        (
                            "from huggingface_hub import hf_hub_download; "
                            f"p = hf_hub_download(repo_id='juliozhao/DocLayout-YOLO-DocStructBench', "
                            f"filename='doclayout_yolo_docstructbench_imgsz1024.pt', "
                            f"cache_dir={str(hub_dir)!r}, local_files_only=True); "
                            "print(p)"
                        ),
                    ],
                    env=dl_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    dl_proc.returncode,
                    0,
                    msg=f"Offline hf_hub_download failed:\n{dl_proc.stdout}\n{dl_proc.stderr}",
                )

    def test_stage_hf_repos_to_local_nvme_dereferences_symlinks_and_pins_refs_main(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        repo_id = "MrLight/dse-qwen2-2b-mrl-v1"
        rev = hc.PINNED_HF_REVISIONS[repo_id]
        pinned = {repo_id: rev}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_hub = tmp_dir / "src_hub"
            dst_hub = tmp_dir / "dst_hub"
            src_repo = src_hub / f"models--{repo_id.replace('/', '--')}"
            blobs_dir = src_repo / "blobs"
            snap_dir = src_repo / "snapshots" / rev
            (snap_dir / "sub").mkdir(parents=True, exist_ok=True)
            blobs_dir.mkdir(parents=True, exist_ok=True)
            (src_repo / "refs").mkdir(parents=True, exist_ok=True)
            # Deliberate trailing newline in src refs/main; dst must strip it.
            (src_repo / "refs" / "main").write_text(f"{rev}\n", encoding="utf-8")

            blob_main = blobs_dir / "blob_weights_bin"
            blob_sub = blobs_dir / "blob_sub_json"
            blob_main.write_bytes(b"MONOLITHIC_BIN_PAYLOAD_123456")
            blob_sub.write_text('{"tok": true}', encoding="utf-8")
            (snap_dir / "config.json").write_text('{"model": "dse"}', encoding="utf-8")

            snap_weights = snap_dir / "pytorch_model.bin"
            snap_sub = snap_dir / "sub" / "tokenizer.json"
            symlink_supported = True
            try:
                os.symlink(blob_main, snap_weights)
                os.symlink(blob_sub, snap_sub)
            except OSError:
                symlink_supported = False
                snap_weights.write_bytes(b"")
                snap_sub.write_text("", encoding="utf-8")

            orig_realpath = os.path.realpath

            def _realpath_sim(path_arg: Any) -> str:
                p_str = str(path_arg)
                if not symlink_supported:
                    if Path(p_str) == snap_weights:
                        return str(blob_main)
                    if Path(p_str) == snap_sub:
                        return str(blob_sub)
                return orig_realpath(path_arg)

            copy2_calls: list[tuple[Path, bool]] = []
            orig_copy2 = shutil.copy2

            def _spy_copy2(src: Any, dst: Any, *, follow_symlinks: bool = True) -> Any:
                copy2_calls.append((Path(src), follow_symlinks))
                return orig_copy2(src, dst, follow_symlinks=follow_symlinks)

            with (
                mock.patch("os.path.realpath", side_effect=_realpath_sim),
                mock.patch("shutil.copy2", side_effect=_spy_copy2),
            ):
                stats = hw.stage_hf_repos_to_local_nvme(src_hub, dst_hub, pinned, max_workers=4)

            self.assertEqual(stats["staged_repos"], 1)
            self.assertEqual(stats["files_copied"], 3)
            self.assertGreater(stats["bytes_copied"], len(b"MONOLITHIC_BIN_PAYLOAD_123456"))
            self.assertGreaterEqual(stats["elapsed_seconds"], 0.0)
            self.assertTrue(copy2_calls)
            self.assertTrue(all(follow for _, follow in copy2_calls))

            dst_repo = dst_hub / f"models--{repo_id.replace('/', '--')}"
            self.assertEqual((dst_repo / "refs" / "main").read_bytes(), rev.encode("utf-8"))
            dst_snap = dst_repo / "snapshots" / rev
            for rel, expected_bytes in (
                ("config.json", b'{"model": "dse"}'),
                ("pytorch_model.bin", b"MONOLITHIC_BIN_PAYLOAD_123456"),
                ("sub/tokenizer.json", b'{"tok": true}'),
            ):
                out_file = dst_snap / rel
                self.assertTrue(out_file.is_file(), f"Missing staged file: {out_file}")
                self.assertFalse(out_file.is_symlink(), f"Staged file must not be a symlink: {out_file}")
                self.assertEqual(out_file.read_bytes(), expected_bytes)

            verified = hw.verify_hf_refs_main_pinned(dst_hub, pinned)
            self.assertTrue(verified["verified"])

            # Second pass with identical file sizes must skip copying.
            with mock.patch("os.path.realpath", side_effect=_realpath_sim):
                stats2 = hw.stage_hf_repos_to_local_nvme(src_hub, dst_hub, pinned, max_workers=4)
            self.assertEqual(stats2["files_copied"], 0)
            self.assertEqual(stats2["bytes_copied"], 0)

    def test_restore_colqwen25_query_prefix_sets_query_prefix_on_processor(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)

        class _FakeProc:
            def __init__(self, prefix: str = "") -> None:
                self.query_prefix = prefix

        class _FakeEnc:
            def __init__(self) -> None:
                self.processor = _FakeProc("")

        enc = _FakeEnc()
        out_enc = hw.restore_colqwen25_query_prefix(enc)
        self.assertEqual(out_enc, "Query: ")
        self.assertEqual(enc.processor.query_prefix, "Query: ")

        proc = _FakeProc("")
        out_proc = hw.restore_colqwen25_query_prefix(proc, prefix="Query: ")
        self.assertEqual(out_proc, "Query: ")
        self.assertEqual(proc.query_prefix, "Query: ")

        with self.assertRaises(RuntimeError):
            hw.restore_colqwen25_query_prefix(types.SimpleNamespace())

        class _ReadOnlyProc:
            @property
            def query_prefix(self) -> str:
                return ""

        with self.assertRaises(RuntimeError):
            hw.restore_colqwen25_query_prefix(_ReadOnlyProc())

    def test_stage_pages_to_local_nvme_and_sharded_b1_mode(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ocr_dir = tmp_dir / "m26"
            dst_pages = tmp_dir / "runtime" / "pages"
            rows = [
                {"page_id": "docA_page_0001", "document_id": "docA", "page_number": 1},
                {"page_id": "docA_page_0002", "document_id": "docA", "page_number": 2},
            ]
            for row in rows:
                img = ocr_dir / "pages" / row["page_id"] / "image.png"
                img.parent.mkdir(parents=True, exist_ok=True)
                img.write_bytes(f"PNG-{row['page_id']}".encode("utf-8"))
            dst_pages.mkdir(parents=True, exist_ok=True)
            (dst_pages / "stale_page_99.png").write_bytes(b"stale")

            st1 = hw.stage_pages_to_local_nvme(rows, dst_pages, src_ocr_dir=ocr_dir, max_workers=4)
            self.assertEqual(st1["total_pages"], 2)
            self.assertEqual(st1["files_copied"], 2)
            self.assertFalse((dst_pages / "stale_page_99.png").exists())
            for row in rows:
                p = dst_pages / f"{row['document_id']}_{row['page_number']}.png"
                self.assertTrue(p.is_file())
                self.assertFalse(p.is_symlink())
                self.assertEqual(p.read_bytes(), f"PNG-{row['page_id']}".encode("utf-8"))

            st2 = hw.stage_pages_to_local_nvme(rows, dst_pages, src_ocr_dir=ocr_dir, max_workers=4)
            self.assertEqual(st2["files_copied"], 0)
            self.assertEqual(st2["bytes_copied"], 0)

            # Verify run_heaven_mode(mode="index-b1") routes num_shards==1 vs num_shards==3 cleanly.
            cache_dir = tmp_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cohort_obj = {
                "queries": {"q0": "hello"},
                "pages": [
                    {"page_id": f"doc0_page_{i:04d}", "document_id": "doc0", "page_number": i}
                    for i in range(1, 6)
                ],
            }
            cohort_bytes = json.dumps(cohort_obj).encode("utf-8")
            (cache_dir / "cohort.json").write_bytes(cohort_bytes)
            (cache_dir / "heaven-queries.json").write_text(
                json.dumps([{"id": "q0", "query": "hello", "doc_ids": []}]), encoding="utf-8"
            )
            policy_path = tmp_dir / "policy.json"
            policy_path.write_text(
                json.dumps({"qrels_read": False, "pilot": {"documents": {"document_ids": ["doc0"]}, "queries": []}}),
                encoding="utf-8",
            )
            ledger_path = tmp_dir / "budget-ledger.json"

            hw.app.remote_calls.clear()
            hw.app._running_app = object()
            hw.app.remote_handler = lambda name, opts, payload: {"container_wall_seconds": 2.0}
            try:
                with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                    hw.run_heaven_mode(
                        mode="index-b1",
                        policy_path=policy_path,
                        ledger_path=ledger_path,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / "b1_single.json",
                        num_shards=1,
                        timeout_s=1200,
                    )
                    single_calls = [c[0] for c in hw.app.remote_calls]
                    self.assertEqual(single_calls, ["index_b1_dla_remote"])

                    hw.app.remote_calls.clear()
                    hw.run_heaven_mode(
                        mode="index-b1",
                        policy_path=policy_path,
                        ledger_path=ledger_path,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / "b1_sharded.json",
                        num_shards=3,
                        timeout_s=1500,
                    )
                    sharded_calls = [c[0] for c in hw.app.remote_calls]
                    self.assertEqual(
                        sharded_calls,
                        [
                            "index_b1_dla_shard_remote",
                            "index_b1_dla_shard_remote",
                            "index_b1_dla_shard_remote",
                            "index_b1_dla_merge_remote",
                        ],
                    )
            finally:
                hw.app._running_app = None

    def test_slice_sorted_cohort_pages_and_merge_b1_dla_shard_layouts(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        pages = [
            {"page_id": f"pid_{i:04d}", "document_id": f"doc{i % 27:02d}", "page_number": (i // 27) + 1}
            for i in range(hc.PAGE_COUNT)
        ]
        shuffled = list(reversed(pages))
        expected_files = sorted(f"{r['document_id']}_{r['page_number']}.png" for r in pages)
        expected_stems = [hw.hc._heaven_clean_name(f) for f in expected_files]

        ranges = hw.plan_sharded_ranges(hc.PAGE_COUNT, 4)
        self.assertEqual([(0, 1347), (1347, 2693), (2693, 4039), (4039, 5385)], ranges)

        shard_dicts: list[dict[str, Any]] = []
        collected_files: list[str] = []
        for idx, (start, stop) in enumerate(ranges):
            sliced = hw._slice_sorted_cohort_pages(shuffled, start, stop)
            s_files = [f"{r['document_id']}_{r['page_number']}.png" for r in sliced]
            self.assertEqual(s_files, expected_files[start:stop])
            collected_files.extend(s_files)
            shard_layout = {
                hw.hc._heaven_clean_name(f): {"orig_shape": [100, 100], "bbox": [{"cls": 1}]}
                for f in s_files
            }
            shard_dicts.append(
                {
                    "shard_index": idx,
                    "num_shards": 4,
                    "start": start,
                    "stop": stop,
                    "filenames": s_files,
                    "layout": shard_layout,
                }
            )
        self.assertEqual(collected_files, expected_files)

        with self.assertRaises(RuntimeError):
            hw._slice_sorted_cohort_pages(shuffled[:-1], 0, 10)
        with self.assertRaises(ValueError):
            hw._slice_sorted_cohort_pages(shuffled, 10, 10)

        merged = hw.merge_b1_dla_shard_layouts(shard_dicts, expected_stems)
        self.assertEqual(len(merged), hc.PAGE_COUNT)
        self.assertEqual(set(merged.keys()), set(expected_stems))

        # Reject duplicate key across shards.
        dup_shards = [dict(d, layout=dict(d["layout"])) for d in shard_dicts]
        dup_key = next(iter(dup_shards[0]["layout"]))
        victim_key = next(iter(dup_shards[1]["layout"]))
        dup_shards[1]["layout"].pop(victim_key)
        dup_shards[1]["layout"][dup_key] = {"orig_shape": [100, 100], "bbox": []}
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            hw.merge_b1_dla_shard_layouts(dup_shards, expected_stems)

        # Reject missing key in a shard.
        miss_shards = [dict(d, layout=dict(d["layout"])) for d in shard_dicts]
        miss_shards[2]["layout"].pop(next(iter(miss_shards[2]["layout"])))
        with self.assertRaises(RuntimeError):
            hw.merge_b1_dla_shard_layouts(miss_shards, expected_stems)

        # Reject empty layout value.
        empty_shards = [dict(d, layout=dict(d["layout"])) for d in shard_dicts]
        empty_key = next(iter(empty_shards[3]["layout"]))
        empty_shards[3]["layout"][empty_key] = {}
        with self.assertRaisesRegex(RuntimeError, "empty|Empty"):
            hw.merge_b1_dla_shard_layouts(empty_shards, expected_stems)

    def test_nvme_staging_and_query_prefix_wired_in_workers(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        cold = hw.compute_pilot_cold_load_metrics(
            probe_elapsed=12.5,
            warm_cuda_load_seconds=40.0,
            hf_nvme_staging_seconds=32.0,
        )
        self.assertAlmostEqual(cold["warm_cuda_load_seconds"], 40.0, places=9)
        self.assertAlmostEqual(cold["hf_nvme_staging_seconds"], 32.0, places=9)
        self.assertAlmostEqual(cold["online_load_seconds"], 72.0, places=9)
        self.assertAlmostEqual(cold["batch_c1a_seconds_est"], 25.0 + 40.0 + 32.0, places=9)

        # F9 worker must load safetensors repos directly from /jev FUSE without /tmp NVMe copy.
        fw_src = (EVIDENCE_DIR / "modal_f9_online_worker.py").read_text(encoding="utf-8")
        self.assertNotIn("_stage_f9_hf_repos_to_local_nvme", fw_src)
        self.assertNotIn("LOCAL_HF_HUB", fw_src)
        self.assertIn("cache_dir=JEV_HF_HUB", fw_src)
        self.assertIn('"HF_HUB_CACHE": JEV_HF_HUB', fw_src)
        self.assertIn('os.environ["HF_HUB_CACHE"] = JEV_HF_HUB', fw_src)

        hw_src = (EVIDENCE_DIR / "modal_heaven_worker.py").read_text(encoding="utf-8")
        self.assertIn("colqwen25_query_prefix", hw_src)
        self.assertIn("sample_cleaned_query_tokens", hw_src)
        self.assertIn("warm_cuda_load_seconds", hw_src)
        self.assertIn("hf_nvme_staging_seconds", hw_src)
        self.assertIn("compute_pilot_cold_load_metrics", hw_src)
        hw_tree = ast.parse(hw_src)
        for fn_name in (
            "_run_heaven_online_eval",
            "pilot_heaven_remote",
            "index_b4_colqwen_merge_remote",
        ):
            fn_node = next(
                n for n in ast.walk(hw_tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
            )
            calls = [
                n.lineno
                for n in ast.walk(fn_node)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "restore_colqwen25_query_prefix"
            ]
            self.assertTrue(calls, f"{fn_name} missing restore_colqwen25_query_prefix() call")

    def test_prefer_mmap_torch_load_sets_mmap_true_on_paths_and_wraps_all_dse_loads(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        self.assertTrue(
            hasattr(hw, "_prefer_mmap_torch_load"),
            "modal_heaven_worker.py must define _prefer_mmap_torch_load",
        )

        load_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def _fake_torch_load(*args: Any, **kwargs: Any) -> str:
            load_calls.append((args, dict(kwargs)))
            return "loaded"

        fake_torch = types.ModuleType("torch")
        fake_torch.load = _fake_torch_load

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with hw._prefer_mmap_torch_load():
                self.assertIsNot(fake_torch.load, _fake_torch_load)
                fake_torch.load("model.bin", map_location="meta", weights_only=True)
                fake_torch.load(Path("model.bin"), map_location="meta", mmap=None)
                fake_torch.load("model.bin", mmap=False)
                fake_torch.load(f=Path("kw_model.bin"), mmap=False)

                buf_default = io.BytesIO(b"payload")
                fake_torch.load(buf_default, map_location="cpu")

                buf_false = io.BytesIO(b"payload")
                fake_torch.load(buf_false, map_location="cpu", mmap=False)

            self.assertIs(fake_torch.load, _fake_torch_load)

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with hw._prefer_mmap_torch_load():
                    raise RuntimeError("boom")
            self.assertIs(fake_torch.load, _fake_torch_load)

        self.assertEqual(len(load_calls), 6)
        self.assertIs(load_calls[0][1].get("mmap"), True)
        self.assertIs(load_calls[1][1].get("mmap"), True)
        self.assertIs(load_calls[2][1].get("mmap"), True)
        self.assertIs(load_calls[3][1].get("mmap"), True)
        self.assertNotIn("mmap", load_calls[4][1])
        self.assertIs(load_calls[5][1].get("mmap"), False)

        # Verify every DSEEncoder(...) and create_encoder("dse") call in modal_heaven_worker.py
        # is enclosed by `with _prefer_mmap_torch_load():`.
        hw_path = EVIDENCE_DIR / "modal_heaven_worker.py"
        hw_tree = ast.parse(hw_path.read_text(encoding="utf-8"), filename=str(hw_path))
        wrapped_fns: set[str] = set()
        unwrapped_sites: list[tuple[str, int, str]] = []

        def _is_prefer_mmap_ctx(expr: ast.AST) -> bool:
            return (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Name)
                and expr.func.id == "_prefer_mmap_torch_load"
            )

        def _call_name(call_node: ast.Call) -> str | None:
            if isinstance(call_node.func, ast.Name):
                return call_node.func.id
            if isinstance(call_node.func, ast.Attribute):
                return call_node.func.attr
            return None

        def _is_dse_load_call(call_node: ast.Call) -> str | None:
            name = _call_name(call_node)
            if name == "DSEEncoder":
                return "DSEEncoder"
            if name == "create_encoder":
                args_vals = [
                    a.value
                    for a in call_node.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ] + [
                    kw.value.value
                    for kw in call_node.keywords
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                ]
                if "dse" in args_vals:
                    return 'create_encoder("dse")'
            return None

        def _visit(node: ast.AST, fn_name: str, in_prefer_mmap: bool) -> None:
            if isinstance(node, ast.With):
                next_flag = in_prefer_mmap or any(
                    _is_prefer_mmap_ctx(item.context_expr) for item in node.items
                )
                for item in node.items:
                    _visit(item.context_expr, fn_name, in_prefer_mmap)
                    if item.optional_vars is not None:
                        _visit(item.optional_vars, fn_name, in_prefer_mmap)
                for stmt in node.body:
                    _visit(stmt, fn_name, next_flag)
                return
            if isinstance(node, ast.Call):
                dse_kind = _is_dse_load_call(node)
                if dse_kind is not None:
                    if in_prefer_mmap:
                        wrapped_fns.add(fn_name)
                    else:
                        unwrapped_sites.append((fn_name, node.lineno, dse_kind))
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit(child, child.name, False)
                else:
                    _visit(child, fn_name, in_prefer_mmap)

        for top_node in hw_tree.body:
            if isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit(top_node, top_node.name, False)

        self.assertEqual(
            unwrapped_sites,
            [],
            f"Found DSE loads not wrapped in _prefer_mmap_torch_load(): {unwrapped_sites}",
        )
        self.assertEqual(
            wrapped_fns,
            {
                "_run_heaven_online_eval",
                "pilot_heaven_remote",
                "index_b2_assemble_vspage_remote",
                "index_b3_dse_shard_remote",
                "index_b3_dse_merge_remote",
            },
        )

    def test_run_heaven_online_eval_end_to_end_and_no_undefined_names_in_workers(self) -> None:
        import builtins
        import collections
        import pickle

        # 1. End-to-end execution of _run_heaven_online_eval with NumPy-backed fake torch.
        _ReturnPair = collections.namedtuple("_ReturnPair", ["values", "indices"])

        def _unwrap(val: Any) -> Any:
            if isinstance(val, _FakeTensor):
                return val.arr
            if isinstance(val, tuple):
                return tuple(_unwrap(x) for x in val)
            return val

        class _FakeTensor:
            def __init__(self, arr: Any) -> None:
                self.arr = np.asarray(arr)

            @property
            def shape(self) -> tuple[int, ...]:
                return self.arr.shape

            @property
            def ndim(self) -> int:
                return self.arr.ndim

            @property
            def T(self) -> "_FakeTensor":
                return _FakeTensor(self.arr.T)

            def float(self) -> "_FakeTensor":
                return _FakeTensor(self.arr.astype(np.float32))

            def to(self, device: Any) -> "_FakeTensor":
                return self

            def detach(self) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return self

            def tolist(self) -> Any:
                return self.arr.tolist()

            def squeeze(self, dim: int | None = None) -> "_FakeTensor":
                return _FakeTensor(np.squeeze(self.arr, axis=dim))

            def unsqueeze(self, dim: int) -> "_FakeTensor":
                return _FakeTensor(np.expand_dims(self.arr, axis=dim))

            def __getitem__(self, idx: Any) -> "_FakeTensor":
                return _FakeTensor(self.arr[_unwrap(idx)])

            def __setitem__(self, idx: Any, val: Any) -> None:
                self.arr[_unwrap(idx)] = _unwrap(val)

            def __invert__(self) -> "_FakeTensor":
                return _FakeTensor(~self.arr)

            def __matmul__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(self.arr @ _unwrap(other))

            def __mul__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(self.arr * _unwrap(other))

            def __rmul__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(_unwrap(other) * self.arr)

            def __add__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(self.arr + _unwrap(other))

            def __radd__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(_unwrap(other) + self.arr)

            def __sub__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(self.arr - _unwrap(other))

            def __rsub__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(_unwrap(other) - self.arr)

            def __neg__(self) -> "_FakeTensor":
                return _FakeTensor(-self.arr)

            def masked_fill(self, mask: Any, value: float) -> "_FakeTensor":
                out = self.arr.copy()
                out[_unwrap(mask)] = value
                return _FakeTensor(out)

            def max(self, dim: int | None = None) -> Any:
                if dim is None:
                    return _FakeTensor(self.arr.max())
                return _ReturnPair(
                    _FakeTensor(self.arr.max(axis=dim)),
                    _FakeTensor(self.arr.argmax(axis=dim).astype(np.int64)),
                )

            def sum(self, dim: int | None = None) -> "_FakeTensor":
                return _FakeTensor(self.arr.sum(axis=dim))

            def topk(self, k: int, dim: int = -1) -> _ReturnPair:
                ax = dim if dim >= 0 else self.arr.ndim + dim
                moved = np.moveaxis(self.arr, ax, -1)
                orig_prefix = moved.shape[:-1]
                flat = moved.reshape(-1, moved.shape[-1])
                idx_rows = np.empty((flat.shape[0], k), dtype=np.int64)
                val_rows = np.empty((flat.shape[0], k), dtype=flat.dtype)
                for r_i in range(flat.shape[0]):
                    row = flat[r_i]
                    order = sorted(range(row.shape[0]), key=lambda c: (-float(row[c]), c))[:k]
                    idx_rows[r_i] = order
                    val_rows[r_i] = row[order] if k > 0 else np.empty(0, dtype=flat.dtype)
                vals_out = np.moveaxis(val_rows.reshape(*orig_prefix, k), -1, ax)
                idxs_out = np.moveaxis(idx_rows.reshape(*orig_prefix, k), -1, ax)
                return _ReturnPair(_FakeTensor(vals_out), _FakeTensor(idxs_out))

            def scatter_(self, dim: int, index: "_FakeTensor", src: Any) -> "_FakeTensor":
                idx_arr = _unwrap(index)
                src_arr = np.broadcast_to(np.asarray(_unwrap(src), dtype=self.arr.dtype), idx_arr.shape)
                np.put_along_axis(self.arr, idx_arr, src_arr, axis=dim)
                return self

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = np.float32
        fake_torch.long = np.int64
        fake_torch.bool = np.bool_
        fake_torch.inf = float("inf")

        def _fake_zeros(*size: Any, dtype: Any = np.float32, device: Any = None) -> _FakeTensor:
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            return _FakeTensor(np.zeros(shape, dtype=dtype))

        fake_torch.zeros = _fake_zeros
        fake_torch.zeros_like = lambda t, dtype=None: _FakeTensor(
            np.zeros_like(_unwrap(t), dtype=dtype or _unwrap(t).dtype)
        )
        fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(np.array(data, dtype=dtype))
        fake_torch.where = lambda cond, x, y: _FakeTensor(np.where(_unwrap(cond), _unwrap(x), _unwrap(y)))
        fake_torch.einsum = lambda eq, a, b: _FakeTensor(np.einsum(eq, _unwrap(a), _unwrap(b)))
        fake_torch.cat = lambda seq, dim=0: _FakeTensor(np.concatenate([_unwrap(t) for t in seq], axis=dim))
        fake_torch.topk = lambda t, k, dim=0: t.topk(k=k, dim=dim)
        fake_torch.load = lambda path, map_location=None, weights_only=False, mmap=None: _FakeTensor(
            pickle.loads(Path(path).read_bytes())
        )
        fake_torch.inference_mode = contextlib.nullcontext
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None)

        fake_nn = types.ModuleType("torch.nn")
        fake_f = types.ModuleType("torch.nn.functional")

        def _fake_normalize(t: _FakeTensor, p: float = 2, dim: int = -1, eps: float = 1e-12) -> _FakeTensor:
            arr = _unwrap(t)
            norms = np.maximum(np.linalg.norm(arr, ord=p, axis=dim, keepdims=True), eps)
            return _FakeTensor(arr / norms)

        fake_f.normalize = _fake_normalize
        fake_nn.functional = fake_f
        fake_torch.nn = fake_nn

        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)

        rng = np.random.default_rng(4242)
        n_pages = 12
        d_dse = 10
        d_col = 8
        s_patches = 6
        page_names = [f"doc_{i // 3:02d}_{i % 3 + 1}.png" for i in range(n_pages)]
        page_ids = [f"doc_{i // 3:02d}_page_{i % 3 + 1:04d}" for i in range(n_pages)]
        page_aliases = dict(zip(page_names, page_ids, strict=True))

        page_emb = _l2_norm_rows(rng.standard_normal((n_pages, d_dse))).astype(np.float32)
        image_emb = _l2_norm_rows(rng.standard_normal((n_pages, s_patches, d_col))).astype(np.float32)

        query_specs = [
            {"id": "q_normal", "query": "revenue growth summary", "key_idx": [1, 3], "non_key_idx": [2, 4, 5]},
            {"id": "q_empty_key", "query": "where is it", "key_idx": [], "non_key_idx": [1, 2, 3]},
            {"id": "q_empty_nonkey", "query": "revenue profit", "key_idx": [1, 2], "non_key_idx": []},
        ]
        q_dse_by_text = {
            q["query"]: _l2_norm_rows(rng.standard_normal((1, d_dse))).astype(np.float32)
            for q in query_specs
        }
        q_col_by_text = {
            q["query"]: _l2_norm_rows(rng.standard_normal((1, 6, d_col))).astype(np.float32)
            for q in query_specs
        }

        cleanup_calls: list[str] = []

        class _FakeDSEEncoder:
            def __init__(self, device: str = "0") -> None:
                self.device = device

            def _process_single_query(self, query_text: str) -> tuple[_FakeTensor, None]:
                return _FakeTensor(q_dse_by_text[query_text].copy()), None

            def cleanup(self) -> None:
                cleanup_calls.append("dse")

        class _FakeColEncoder:
            def __init__(self, device: str = "0") -> None:
                self.device = device
                self.processor = types.SimpleNamespace(query_prefix="")

            def _process_single_query(self, query_text: str) -> tuple[_FakeTensor, _FakeTensor]:
                assert self.processor.query_prefix == "Query: "
                idx = next(i for i, q in enumerate(query_specs) if q["query"] == query_text)
                return _FakeTensor(q_col_by_text[query_text].copy()), _FakeTensor(np.array([[idx]]))

            def cleanup(self) -> None:
                cleanup_calls.append("col")

        class _FakeQueryPreprocessor:
            def __init__(self, model: str = "colqwen25") -> None:
                self.model = model

            def decode_query(self, ids_1d: list[int]) -> int:
                return int(ids_1d[0])

            def clean_tokens(self, q_idx: int) -> tuple[list[int], int]:
                return [1], int(q_idx)

            def get_pos_tags(self, q_idx: int, mask: list[int]) -> dict[str, list[int]]:
                spec = query_specs[q_idx]
                return {"key": list(spec["key_idx"]), "non_key": list(spec["non_key_idx"])}

        fake_ret_utils = types.ModuleType("utils")
        fake_ret_utils.split_query = lambda pos_tags: (pos_tags["key"], pos_tags["non_key"])

        fake_dse_mod = types.SimpleNamespace(DSEEncoder=_FakeDSEEncoder)
        fake_col_mod = types.SimpleNamespace(ColQwen25Encoder=_FakeColEncoder)
        fake_prep_mod = types.SimpleNamespace(QueryPreprocessor=_FakeQueryPreprocessor)

        def _fake_import_heaven(subdir: str, module_names: list[str] | tuple[str, ...]) -> tuple[Any, ...]:
            mapping_mods = {
                ("indexing/encode", "dse_encoder"): fake_dse_mod,
                ("indexing/encode", "colqwen25_encoder"): fake_col_mod,
                ("retrieval/heaven", "preprocess"): fake_prep_mod,
                ("retrieval/heaven", "utils"): fake_ret_utils,
            }
            return tuple(mapping_mods[(subdir, m)] for m in module_names)

        # Exercise both multi-chunk mode (max_chunks > 1) and single-chunk mode (max_chunks == 1).
        for multi_chunk in (True, False):
            cleanup_calls.clear()
            n_chunks = 7 if multi_chunk else n_pages
            page_to_chunks = (
                [[i % n_chunks, (i + 3) % n_chunks] if i % 3 == 0 else [i % n_chunks] for i in range(n_pages)]
                if multi_chunk
                else [[i] for i in range(n_pages)]
            )
            chunk_to_pages: dict[str, list[str]] = {f"chunk_{c}": [] for c in range(n_chunks)}
            for p_i, clist in enumerate(page_to_chunks):
                for c_i in clist:
                    chunk_to_pages[f"chunk_{c_i}"].append(page_names[p_i])
            vs_page_emb = _l2_norm_rows(rng.standard_normal((n_chunks, d_dse))).astype(np.float32)

            with tempfile.TemporaryDirectory() as tmp:
                ds_dir = Path(tmp) / "ViDoSeek"
                ds_dir.mkdir(parents=True, exist_ok=True)
                (ds_dir / "embeddings_mapping.json").write_text(
                    json.dumps({name: i for i, name in enumerate(page_names)}), encoding="utf-8"
                )
                (ds_dir / "vs-page_embeddings_mapping.json").write_text(
                    json.dumps({f"chunk_{c}": c for c in range(n_chunks)}), encoding="utf-8"
                )
                (ds_dir / "layout_chunk_mapping_postprocessed.json").write_text(
                    json.dumps(chunk_to_pages), encoding="utf-8"
                )
                (ds_dir / "vs-page_embeddings_dse.pt").write_bytes(pickle.dumps(vs_page_emb))
                (ds_dir / "embeddings_dse.pt").write_bytes(pickle.dumps(page_emb))
                (ds_dir / "embeddings_colqwen25.pt").write_bytes(pickle.dumps(image_emb))

                with (
                    mock.patch.dict(
                        sys.modules,
                        {
                            "torch": fake_torch,
                            "torch.nn": fake_nn,
                            "torch.nn.functional": fake_f,
                            "utils": fake_ret_utils,
                        },
                    ),
                    mock.patch.object(hw, "_configure_hf_env", lambda **kw: None),
                    mock.patch.object(hw, "_ensure_transformers_cache_symlink", lambda *a, **kw: None),
                    mock.patch.object(hw, "_import_heaven_modules", side_effect=_fake_import_heaven),
                ):
                    online_res = hw._run_heaven_online_eval(
                        dataset_dir=ds_dir,
                        query_rows=[{"id": q["id"], "query": q["query"]} for q in query_specs],
                        page_aliases=page_aliases,
                        k_stage1=8,
                        warmup_queries=2,
                        alpha=0.1,
                        filter_ratio_stage1=0.5,
                        filter_ratio_stage2=0.25,
                        beta=0.3,
                        batch_size=5,
                    )

                self.assertEqual(cleanup_calls, ["dse", "col"])
                self.assertEqual(len(online_res["results"]), len(query_specs))
                self.assertGreaterEqual(online_res["load_seconds"], 0.0)
                self.assertGreaterEqual(online_res["warmup_seconds"], 0.0)

                for q_spec, res_row in zip(query_specs, online_res["results"], strict=True):
                    qtext = q_spec["query"]
                    self.assertEqual(res_row["query_id"], q_spec["id"])
                    self.assertGreaterEqual(res_row["latency_ms"], 0.0)
                    q_col = q_col_by_text[qtext][0]
                    k_idx = q_spec["key_idx"]
                    nk_idx = q_spec["non_key_idx"]
                    q_key_arr = q_col[k_idx] if k_idx else np.zeros((0, d_col), dtype=np.float32)
                    q_nk_arr = q_col[nk_idx] if nk_idx else np.zeros((0, d_col), dtype=np.float32)
                    ref = hc.score_heaven_3eea5ca6_single_query(
                        q_dse_by_text[qtext][0],
                        vs_page_emb,
                        page_emb,
                        page_to_chunks,
                        q_key_arr,
                        q_nk_arr,
                        image_emb,
                        page_ids,
                        alpha=0.1,
                        filter_ratio_stage1=0.5,
                        k=8,
                        filter_ratio_stage2=0.25,
                        beta=0.3,
                        top_k_out=20,
                    )
                    self.assertEqual(res_row["top20_ids"], ref["top20_page_ids"])
                    self.assertEqual(res_row["stage1_top200_page_ids"], ref["stage1_top200_page_ids"])
                    self.assertEqual(res_row["stage2_top50_page_ids"], ref["stage2_top50_page_ids"])
                    for pid in ref["top20_page_ids"]:
                        self.assertLessEqual(
                            abs(res_row["top20_scores"][pid] - ref["top20_scores"][pid]),
                            1e-6,
                        )

        # 2. Static Python lexical scope audit across ALL scopes in both Modal workers.
        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}

        def _collect_bindings(stmts: list[ast.stmt]) -> tuple[set[str], set[str], set[str]]:
            bound: set[str] = set()
            globs: set[str] = set()
            nonlocs: set[str] = set()

            class _BindVisitor(ast.NodeVisitor):
                def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                    bound.add(node.name)

                def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                    bound.add(node.name)

                def visit_ClassDef(self, node: ast.ClassDef) -> None:
                    bound.add(node.name)

                def visit_Lambda(self, node: ast.Lambda) -> None:
                    return

                def visit_Global(self, node: ast.Global) -> None:
                    globs.update(node.names)

                def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
                    nonlocs.update(node.names)

                def visit_Import(self, node: ast.Import) -> None:
                    for alias in node.names:
                        bound.add(alias.asname or alias.name.split(".")[0])

                def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                    for alias in node.names:
                        if alias.name != "*":
                            bound.add(alias.asname or alias.name)

                def visit_Name(self, node: ast.Name) -> None:
                    if isinstance(node.ctx, (ast.Store, ast.Del)):
                        bound.add(node.id)

                def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
                    if node.name:
                        bound.add(node.name)
                    if node.type is not None:
                        self.visit(node.type)
                    for body_stmt in node.body:
                        self.visit(body_stmt)

                def visit_MatchAs(self, node: ast.MatchAs) -> None:
                    if node.name:
                        bound.add(node.name)
                    if node.pattern is not None:
                        self.visit(node.pattern)

                def visit_MatchStar(self, node: ast.MatchStar) -> None:
                    if node.name:
                        bound.add(node.name)

                def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
                    if node.rest:
                        bound.add(node.rest)
                    for k_pat, v_pat in zip(node.keys, node.patterns):
                        self.visit(k_pat)
                        self.visit(v_pat)

                def visit_ListComp(self, node: ast.ListComp) -> None:
                    self.visit(node.generators[0].iter)
                    for inner in ast.walk(node):
                        if isinstance(inner, ast.NamedExpr):
                            bound.add(inner.target.id)

                visit_SetComp = visit_ListComp
                visit_DictComp = visit_ListComp
                visit_GeneratorExp = visit_ListComp

            visitor = _BindVisitor()
            for s in stmts:
                visitor.visit(s)
            return (bound - globs - nonlocs), globs, nonlocs

        def _param_names(args_node: ast.arguments) -> set[str]:
            names = {a.arg for a in args_node.posonlyargs + args_node.args + args_node.kwonlyargs}
            if args_node.vararg is not None:
                names.add(args_node.vararg.arg)
            if args_node.kwarg is not None:
                names.add(args_node.kwarg.arg)
            return names

        undefined_hits: list[tuple[str, int, str, str]] = []
        for fname in self.WORKER_FILES:
            src_path = EVIDENCE_DIR / fname
            tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
            mod_bound, _, _ = _collect_bindings(tree.body)

            def _walk_scope(node: ast.AST, stack: list[tuple[str, set[str]]], mod_names: set[str]) -> None:
                if isinstance(node, ast.Name):
                    if isinstance(node.ctx, ast.Load) and node.id not in builtin_names:
                        if not any(node.id in names for _, names in reversed(stack)):
                            undefined_hits.append((fname, node.lineno, stack[-1][0], node.id))
                    return
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in node.decorator_list:
                        _walk_scope(dec, stack, mod_names)
                    for d in node.args.defaults:
                        _walk_scope(d, stack, mod_names)
                    for kd in node.args.kw_defaults:
                        if kd is not None:
                            _walk_scope(kd, stack, mod_names)
                    local_b, glob_s, nonloc_s = _collect_bindings(node.body)
                    for g in glob_s:
                        if g not in mod_names and g not in builtin_names:
                            undefined_hits.append((fname, node.lineno, node.name, f"global:{g}"))
                    for nl in nonloc_s:
                        if not any(nl in names for kind, names in stack if kind.startswith("fn:")):
                            undefined_hits.append((fname, node.lineno, node.name, f"nonlocal:{nl}"))
                    fn_stack = [*stack, (f"fn:{node.name}", _param_names(node.args) | local_b)]
                    for stmt in node.body:
                        _walk_scope(stmt, fn_stack, mod_names)
                    return
                if isinstance(node, ast.ClassDef):
                    for dec in node.decorator_list:
                        _walk_scope(dec, stack, mod_names)
                    for base in node.bases:
                        _walk_scope(base, stack, mod_names)
                    for kw in node.keywords:
                        _walk_scope(kw.value, stack, mod_names)
                    cls_b, _, _ = _collect_bindings(node.body)
                    cls_stack = [*stack, (f"cls:{node.name}", cls_b)]
                    for stmt in node.body:
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _walk_scope(stmt, stack, mod_names)
                        else:
                            _walk_scope(stmt, cls_stack, mod_names)
                    return
                if isinstance(node, ast.Lambda):
                    for d in node.args.defaults:
                        _walk_scope(d, stack, mod_names)
                    for kd in node.args.kw_defaults:
                        if kd is not None:
                            _walk_scope(kd, stack, mod_names)
                    lam_stack = [*stack, ("fn:<lambda>", _param_names(node.args))]
                    _walk_scope(node.body, lam_stack, mod_names)
                    return
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    _walk_scope(node.generators[0].iter, stack, mod_names)
                    comp_b: set[str] = set()
                    comp_stack = [*stack, ("comp", comp_b)]
                    for idx_g, gen in enumerate(node.generators):
                        if idx_g > 0:
                            _walk_scope(gen.iter, comp_stack, mod_names)
                        for sub in ast.walk(gen.target):
                            if isinstance(sub, ast.Name):
                                comp_b.add(sub.id)
                        for cond in gen.ifs:
                            _walk_scope(cond, comp_stack, mod_names)
                    if isinstance(node, ast.DictComp):
                        _walk_scope(node.key, comp_stack, mod_names)
                        _walk_scope(node.value, comp_stack, mod_names)
                    else:
                        _walk_scope(node.elt, comp_stack, mod_names)
                    return
                for child in ast.iter_child_nodes(node):
                    _walk_scope(child, stack, mod_names)

            init_stack = [("mod", mod_bound)]
            for top_stmt in tree.body:
                _walk_scope(top_stmt, init_stack, mod_bound)

        self.assertEqual(
            undefined_hits,
            [],
            f"Found undefined closure/local/global variables in worker modules: {undefined_hits}",
        )

    def test_extract_pilot_raw_scores_ref_and_f9_pilot_uses_payload_not_m28_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)

            pages = [
                {"page_id": "docA_page_0001", "document_id": "docA", "page_number": 1},
                {"page_id": "docA_page_0002", "document_id": "docA", "page_number": 2},
                {"page_id": "docB_page_0001", "document_id": "docB", "page_number": 1},
            ]
            pilot_queries = [
                {"query_id": "q1", "query": "first pilot question"},
                {"query_id": "q2", "query": "second pilot question"},
            ]
            cohort_obj = {
                "queries": {
                    "q1": "first pilot question",
                    "q2": "second pilot question",
                    "q_extra": "non pilot query",
                },
                "pages": pages,
            }
            cohort_bytes = json.dumps(cohort_obj).encode("utf-8")
            (cache_dir / "cohort.json").write_bytes(cohort_bytes)
            cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()

            policy_path = tmp_dir / "benchmark-policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "pilot": {
                            "query_ids": ["q1", "q2"],
                            "queries": pilot_queries,
                        },
                        "static_anchor": [0.0, 0.1, 0.9],
                        "f9_lambda": 0.9,
                        "static_lambda": 0.8,
                    }
                ),
                encoding="utf-8",
            )

            frozen_policy_path = tmp_dir / "frozen-policy.json"
            sa_state = {
                "anchor": [0.0, 0.1, 0.9],
                "log_anchor": [-10.0, -2.3025850929940455, -0.10536051565782628],
                "delta.weight": [[0.0] * 13 for _ in range(3)],
                "delta.bias": [0.0, 0.0, 0.0],
            }
            frozen_policy_path.write_text(
                json.dumps({"transfer": {"state_dicts": {"qpaf_sa": sa_state}}}),
                encoding="utf-8",
            )

            # Write Parquet with unsorted page_ids and an extra non-pilot query.
            pq_path = tmp_dir / "raw_scores.parquet"
            table = pa.table(
                {
                    "query_id": ["q1", "q1", "q2", "q2", "q_extra"],
                    "page_id": [
                        "docB_page_0001",
                        "docA_page_0001",
                        "docA_page_0002",
                        "docA_page_0001",
                        "docB_page_0001",
                    ],
                    "bm25_score": [1.25, 2.5, 0.5, 3.0, 9.0],
                    "dense_score": [0.4, 0.7, 0.2, 0.8, 0.1],
                    "visual_score": [11.5, 14.0, 8.25, 16.5, 4.0],
                }
            )
            pq.write_table(table, pq_path)
            pq_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()

            ref_json_path = cache_dir / "pilot-f9-ref10.json"

            # SHA mismatch must fail without writing output.
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                he.extract_pilot_raw_scores_reference(pq_path, ["q1", "q2"], ref_json_path)
            self.assertFalse(ref_json_path.exists())

            with mock.patch.dict(hc.FROZEN_INPUT_SHA256, {"raw_scores.parquet": pq_sha}):
                # Missing pilot query rows must fail.
                with self.assertRaisesRegex(ValueError, "q_missing"):
                    he.extract_pilot_raw_scores_reference(pq_path, ["q1", "q_missing"], ref_json_path)

                # Extract via CLI subcommand `extract-pilot-ref`.
                cli_buf = io.StringIO()
                with contextlib.redirect_stdout(cli_buf):
                    rc = he.main(
                        [
                            "extract-pilot-ref",
                            "--policy",
                            str(policy_path),
                            "--raw-scores",
                            str(pq_path),
                            "--out",
                            str(ref_json_path),
                        ]
                    )
                self.assertEqual(rc, 0)
                cli_out = json.loads(cli_buf.getvalue())
                self.assertEqual(cli_out["status"], "ok")
                self.assertIs(cli_out["qrels_read"], False)
                self.assertEqual(cli_out["row_count"], 4)

            self.assertTrue(ref_json_path.is_file())
            extracted = json.loads(ref_json_path.read_text(encoding="utf-8"))
            self.assertIs(extracted["qrels_read"], False)
            self.assertEqual(extracted["raw_scores_sha256"], pq_sha)
            self.assertEqual(extracted["pilot_qids"], ["q1", "q2"])
            self.assertEqual(set(extracted["rows_by_qid"].keys()), {"q1", "q2"})
            self.assertEqual(
                extracted["rows_by_qid"]["q1"],
                [
                    ["docA_page_0001", 2.5, 0.7, 14.0],
                    ["docB_page_0001", 1.25, 0.4, 11.5],
                ],
            )
            self.assertEqual(
                extracted["rows_by_qid"]["q2"],
                [
                    ["docA_page_0001", 3.0, 0.8, 16.5],
                    ["docA_page_0002", 0.5, 0.2, 8.25],
                ],
            )

            fw = _import_worker_with_stub("modal_f9_online_worker.py", is_local=True)
            self.assertFalse(hasattr(fw, "M28_RAW_SCORES_PARQUET"))
            ledger_path = tmp_dir / "budget-ledger.json"
            out_path = tmp_dir / "pilot-f9.json"

            # Verify `run_f9_mode(mode="pilot")` reads `pilot-f9-ref10.json` using pure stdlib JSON
            # (with pyarrow explicitly blocked) and validates SHA before reserving GPU escrow.
            bad_ref = dict(extracted, raw_scores_sha256="0" * 64)
            bad_cache = tmp_dir / "bad_cache"
            bad_cache.mkdir(parents=True, exist_ok=True)
            (bad_cache / "cohort.json").write_bytes(cohort_bytes)
            (bad_cache / "pilot-f9-ref10.json").write_text(json.dumps(bad_ref), encoding="utf-8")

            fw.app.remote_calls.clear()
            fw.app._running_app = object()
            try:
                with (
                    mock.patch.dict(
                        sys.modules,
                        {"pyarrow": None, "pyarrow.parquet": None},
                    ),
                    mock.patch.dict(
                        fw.hc.FROZEN_INPUT_SHA256,
                        {"cohort.json": cohort_sha, "raw_scores.parquet": pq_sha},
                    ),
                ):
                    with self.assertRaises(ValueError):
                        fw.run_f9_mode(
                            mode="pilot",
                            policy_path=policy_path,
                            ledger_path=ledger_path,
                            cache_dir=bad_cache,
                            out_path=out_path,
                            frozen_policy_path=frozen_policy_path,
                            timeout_s=600,
                        )
                    self.assertEqual(fw.app.remote_calls, [])

                    fw.app.remote_handler = lambda name, opts, payload: {
                        "qrels_read": False,
                        "container_wall_seconds": 3.0,
                    }
                    res_local = fw.run_f9_mode(
                        mode="pilot",
                        policy_path=policy_path,
                        ledger_path=ledger_path,
                        cache_dir=cache_dir,
                        out_path=out_path,
                        frozen_policy_path=frozen_policy_path,
                        timeout_s=600,
                    )
            finally:
                fw.app._running_app = None

            self.assertIs(res_local["qrels_read"], False)
            self.assertEqual(len(fw.app.remote_calls), 1)
            fn_name, _, call_args, _ = fw.app.remote_calls[0]
            self.assertEqual(fn_name, "pilot_f9_online_remote")
            sent_payload = call_args[0]
            self.assertEqual(sent_payload["pilot_reference_scores"], extracted)

            # Verify `.venv` (which lacks pyarrow/numpy) runs `run_f9_mode(mode="pilot")` cleanly.
            venv_python = _find_venv_python(EVIDENCE_DIR)
            if venv_python is not None:
                venv_out = tmp_dir / "pilot-f9-venv.json"
                venv_ledger = tmp_dir / "ledger-venv.json"
                venv_script = "\n".join(
                    [
                        "import json, sys, types",
                        "from pathlib import Path",
                        f"sys.path.insert(0, {str(EVIDENCE_DIR)!r})",
                        "stub = types.ModuleType('modal')",
                        "stub.is_local = lambda: True",
                        "class _Img:",
                        "    @classmethod",
                        "    def debian_slim(cls, **kw): return cls()",
                        "    def pip_install_from_requirements(self, *a, **kw): return self",
                        "    def pip_install(self, *a, **kw): return self",
                        "    def env(self, *a, **kw): return self",
                        "    def add_local_dir(self, *a, **kw): return self",
                        "    def add_local_file(self, *a, **kw): return self",
                        "class _Vol:",
                        "    @classmethod",
                        "    def from_name(cls, *a, **kw): return cls()",
                        "    def with_mount_options(self, **kw): return self",
                        "class _Fn:",
                        "    def __init__(self, f): self._fn = f",
                        "    def with_options(self, **kw): return self",
                        "    def remote(self, payload): return {'qrels_read': False, 'container_wall_seconds': 2.0, 'has_ref': 'pilot_reference_scores' in payload}",
                        "class _App:",
                        "    def __init__(self, name): self._running_app = object()",
                        "    def function(self, **kw): return lambda f: _Fn(f)",
                        "    def local_entrypoint(self): return lambda f: f",
                        "stub.Image = _Img",
                        "stub.Volume = _Vol",
                        "stub.App = _App",
                        "sys.modules['modal'] = stub",
                        "import modal_f9_online_worker as fw",
                        f"fw.hc.FROZEN_INPUT_SHA256['cohort.json'] = {cohort_sha!r}",
                        f"fw.hc.FROZEN_INPUT_SHA256['raw_scores.parquet'] = {pq_sha!r}",
                        (
                            "out = fw.run_f9_mode("
                            "mode='pilot', "
                            f"policy_path=Path({str(policy_path)!r}), "
                            f"ledger_path=Path({str(venv_ledger)!r}), "
                            f"cache_dir=Path({str(cache_dir)!r}), "
                            f"out_path=Path({str(venv_out)!r}), "
                            f"frozen_policy_path=Path({str(frozen_policy_path)!r}), "
                            "timeout_s=600)"
                        ),
                        "assert out.get('has_ref') is True",
                        "assert 'pyarrow' not in sys.modules and 'numpy' not in sys.modules",
                        "print('VENV_F9_PILOT_PAYLOAD_OK')",
                    ]
                )
                env = os.environ.copy()
                env["PYTHONUTF8"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                proc = subprocess.run(
                    [str(venv_python), "-c", venv_script],
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f".venv run_f9_mode failed:\n{proc.stdout}\n{proc.stderr}")
                self.assertIn("VENV_F9_PILOT_PAYLOAD_OK", proc.stdout)

            # Verify `pilot_f9_online_remote` reads `payload["pilot_reference_scores"]`
            # without `/m28/.../raw_scores.parquet` or `pyarrow`.
            sorted_pids = sorted(p["page_id"] for p in pages)
            pid_to_idx = {pid: idx for idx, pid in enumerate(sorted_pids)}
            score_by_qid = {
                "q1": (
                    np.array([2.5, 0.0, 1.25], dtype=np.float64),
                    np.array([0.7, 0.0, 0.4], dtype=np.float64),
                    np.array([14.0, 0.0, 11.5], dtype=np.float64),
                ),
                "q2": (
                    np.array([3.0, 0.5, 0.0], dtype=np.float64),
                    np.array([0.8, 0.2, 0.0], dtype=np.float64),
                    np.array([16.5, 8.25, 0.0], dtype=np.float64),
                ),
            }
            fake_cpu_data = {
                "page_ids": sorted_pids,
                "page_id_to_idx": pid_to_idx,
                "documents": ["docA", "docA", "docB"],
                "texts": ["t0", "t1", "t2"],
            }

            class _FakeCudaArr:
                def __init__(self, arr: np.ndarray) -> None:
                    self._arr = np.asarray(arr, dtype=np.float64)

                def cpu(self) -> "_FakeCudaArr":
                    return self

                def numpy(self) -> np.ndarray:
                    return self._arr

            class _FakeGate:
                def __call__(self, values: Any, scores: Any, mask: Any) -> tuple[list[_FakeCudaArr], None]:
                    # Mean across channels to give deterministic 1D base score per page.
                    arr = np.asarray(scores.arr, dtype=np.float64)
                    return [_FakeCudaArr(arr[0].mean(axis=1))], None

            class _FakeTensorObj:
                def __init__(self, arr: Any) -> None:
                    self.arr = np.asarray(arr, dtype=np.float64)

            fake_torch = types.ModuleType("torch")
            fake_torch.bfloat16 = "bf16"
            fake_torch.float32 = "fp32"
            fake_torch.float64 = np.float64
            fake_torch.__version__ = "2.7.1-fake"
            fake_torch.version = types.SimpleNamespace(cuda="12.6")
            fake_torch.cuda = types.SimpleNamespace(
                reset_peak_memory_stats=lambda: None,
                empty_cache=lambda: None,
                synchronize=lambda: None,
                max_memory_allocated=lambda: int(12.0 * (1024**3)),
                get_device_name=lambda idx: "NVIDIA L4",
            )
            fake_torch.as_tensor = lambda data, dtype=None: _FakeTensorObj(data)
            fake_torch.no_grad = contextlib.nullcontext

            fake_qpaf = types.ModuleType("qpaf")
            fake_qpaf_lab = types.ModuleType("qpaf.lab")
            fake_qpaf_rerank = types.ModuleType("qpaf.lab.rerank")
            fake_qpaf_rerank.minmax = lambda x: he._minmax_1d(np.asarray(x, dtype=np.float64))
            fake_qpaf_m12 = types.ModuleType("qpaf.m12")
            fake_qpaf_features = types.ModuleType("qpaf.m12.features")
            fake_qpaf_features.build_features = lambda scores, queries, pids, query_length_cap=64: types.SimpleNamespace(
                values=None, scores=scores, mask=None
            )

            def _fake_arm_query(*, query_text, arm, lam, cpu_data, dense_gpu, visual_gpu, valid_tokens, models):
                qid = "q1" if "first" in query_text else "q2"
                ref_rows = extracted["rows_by_qid"][qid]
                cand_pids = [row[0] for row in ref_rows]
                ranked = [row[0] for row in sorted(ref_rows, key=lambda r: (-r[3], r[0].encode("utf-8")))]
                return {
                    "ranked_top20": ranked,
                    "latency_ms": 42.0,
                    "raw_channels": score_by_qid[qid],
                    "sidecar": {"candidate_pool_page_ids": cand_pids},
                }

            def _fake_rerank(*, query_text, base_scores, cand_pids, cand_corpus_idx, lam, texts, models):
                qid = "q1" if "first" in query_text else "q2"
                ref_rows = extracted["rows_by_qid"][qid]
                ranked = [row[0] for row in sorted(ref_rows, key=lambda r: (-r[3], r[0].encode("utf-8")))]
                return {"ranked_top20": ranked}

            fw_remote = _import_worker_with_stub("modal_f9_online_worker.py", is_local=False)
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "pyarrow": None,
                        "pyarrow.parquet": None,
                        "torch": fake_torch,
                        "qpaf": fake_qpaf,
                        "qpaf.lab": fake_qpaf_lab,
                        "qpaf.lab.rerank": fake_qpaf_rerank,
                        "qpaf.m12": fake_qpaf_m12,
                        "qpaf.m12.features": fake_qpaf_features,
                    },
                ),
                mock.patch.dict(fw_remote.hc.FROZEN_INPUT_SHA256, {"raw_scores.parquet": pq_sha}),
                mock.patch.object(fw_remote, "_load_m26_and_m28_cpu_artifacts", return_value=fake_cpu_data),
                mock.patch.object(fw_remote, "_mount_cuda_indices", return_value=(None, None, None)),
                mock.patch.object(
                    fw_remote,
                    "_load_models_and_gate",
                    return_value={
                        "static_anchor_arr": np.array([0.0, 0.1, 0.9], dtype=np.float64),
                        "sa_gate": _FakeGate(),
                    },
                ),
                mock.patch.object(fw_remote, "_run_independent_arm_query", side_effect=_fake_arm_query),
                mock.patch.object(fw_remote, "_rerank_and_select_top20", side_effect=_fake_rerank),
            ):
                remote_res = fw_remote.pilot_f9_online_remote(sent_payload)

            self.assertIs(remote_res["qrels_read"], False)
            self.assertEqual(remote_res["pilot_reference_source"], "local_json_payload")
            self.assertEqual(remote_res["pilot_reference_row_count"], 4)
            self.assertEqual(remote_res["bm25_max_abs_diff"], 0.0)
            self.assertEqual(remote_res["dense_max_abs_diff"], 0.0)
            self.assertEqual(remote_res["visual_max_abs_diff"], 0.0)
            self.assertEqual(remote_res["candidate_jaccard_min"], 1.0)
            self.assertEqual(remote_res["static_top20_overlap_min"], 1.0)
            self.assertEqual(remote_res["qpaf_top20_overlap_min"], 1.0)
            self.assertFalse(remote_res["fallback_probed"])

            # Remote entrypoint must also reject missing or SHA-mismatched pilot reference payloads.
            with mock.patch.dict(sys.modules, {"torch": fake_torch, "qpaf.lab.rerank": fake_qpaf_rerank, "qpaf.m12.features": fake_qpaf_features}):
                with mock.patch.dict(fw_remote.hc.FROZEN_INPUT_SHA256, {"raw_scores.parquet": pq_sha}):
                    with self.assertRaisesRegex(ValueError, "pilot_reference_scores"):
                        fw_remote.pilot_f9_online_remote({k: v for k, v in sent_payload.items() if k != "pilot_reference_scores"})
                    with self.assertRaisesRegex(ValueError, "raw_scores_sha256"):
                        fw_remote.pilot_f9_online_remote({**sent_payload, "pilot_reference_scores": bad_ref})

    def test_parallel_shard_dispatch_threadsafe_ledger_and_cap_update(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. `update_ledger_cap` preserves all prior entries verbatim and updates `remaining_usd`.
            cap_ledger = tmp_dir / "cap-ledger.json"
            hc.load_or_init_ledger(cap_ledger, cap_usd=3.50)
            hc.reserve_job(cap_ledger, job_id="prior-timeout", phase="pilot", timeout_seconds=600, notes="timeout note")
            hc.reconcile_job(
                cap_ledger,
                job_id="prior-timeout",
                status="timeout_or_cancelled",
                local_wall_seconds=610.0,
                error="TimeoutError: hit 600s",
            )
            hc.reserve_job(cap_ledger, job_id="prior-ok", phase="pilot", timeout_seconds=600, notes="ok note")
            hc.reconcile_job(
                cap_ledger,
                job_id="prior-ok",
                status="completed",
                container_wall_seconds=250.0,
                local_wall_seconds=260.0,
            )
            before = json.loads(cap_ledger.read_bytes().decode("utf-8"))
            before_entries = copy.deepcopy(before["entries"])
            note = "User approved Option 1 post-pilot cap raise from $3.50 to $8.00 USD"

            updated = hc.update_ledger_cap(cap_ledger, new_cap_usd=8.0, note=note)
            self.assertEqual(updated["entries"], before_entries)
            self.assertEqual(updated["cap_usd"], 8.0)
            self.assertEqual(updated["initial_cap_usd"], 3.5)
            self.assertEqual(updated["cap_adjustment_note"], note)
            self.assertAlmostEqual(updated["reconciled_usd"], before["reconciled_usd"], places=12)
            self.assertAlmostEqual(updated["remaining_usd"], 8.0 - before["reconciled_usd"], places=12)

            persisted = json.loads(cap_ledger.read_bytes().decode("utf-8"))
            self.assertEqual(persisted["entries"], before_entries)
            self.assertEqual(persisted["cap_usd"], 8.0)
            self.assertEqual(persisted["initial_cap_usd"], 3.5)
            self.assertEqual(persisted["cap_adjustment_note"], note)

            with self.assertRaises(hc.BudgetExceededError):
                hc.update_ledger_cap(cap_ledger, new_cap_usd=0.05, note="below committed")

            # Subsequent reserve/reconcile must preserve initial_cap_usd and cap_adjustment_note.
            hc.reserve_job(cap_ledger, job_id="post-raise", phase="B1", timeout_seconds=300)
            after_post = hc.reconcile_job(
                cap_ledger,
                job_id="post-raise",
                status="completed",
                container_wall_seconds=50.0,
                local_wall_seconds=52.0,
            )
            self.assertEqual(after_post["cap_usd"], 8.0)
            self.assertEqual(after_post["initial_cap_usd"], 3.5)
            self.assertEqual(after_post["cap_adjustment_note"], note)

            # 2. Concurrent `index-b3` (8 shards) runs in waves of max_workers=4, orders results 0..7,
            #    uses merge timeout <= 600s, and cleanly reserves & reconciles all 9 jobs under _LEDGER_LOCK.
            cache_dir = tmp_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cohort_obj = {
                "queries": {"q0": "hello"},
                "pages": [
                    {"page_id": f"doc0_page_{i:04d}", "document_id": "doc0", "page_number": i}
                    for i in range(1, 17)
                ],
            }
            cohort_bytes = json.dumps(cohort_obj).encode("utf-8")
            (cache_dir / "cohort.json").write_bytes(cohort_bytes)
            (cache_dir / "heaven-queries.json").write_text(
                json.dumps([{"id": "q0", "query": "hello", "doc_ids": []}]), encoding="utf-8"
            )
            policy_path = tmp_dir / "policy.json"
            policy_path.write_text(
                json.dumps({"qrels_read": False, "pilot": {"documents": {"document_ids": ["doc0"]}, "queries": []}}),
                encoding="utf-8",
            )
            ledger_path = tmp_dir / "concurrent-ledger.json"
            out_path = tmp_dir / "b3-8shards.json"

            state_lock = threading.Lock()
            active_shards = 0
            max_active_shards = 0
            merge_seen_after_shards = False

            def _concurrent_handler(fn_name: str, opts: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
                nonlocal active_shards, max_active_shards, merge_seen_after_shards
                if fn_name == "index_b3_dse_shard_remote":
                    with state_lock:
                        active_shards += 1
                        max_active_shards = max(max_active_shards, active_shards)
                    try:
                        # Variable sleep encourages out-of-order completion across threads.
                        s_idx = int(payload["shard_index"])
                        time.sleep(0.05 if s_idx % 2 == 0 else 0.015)
                        return {
                            "shard_index": s_idx,
                            "num_shards": payload["num_shards"],
                            "container_wall_seconds": 1.0 + 0.1 * s_idx,
                        }
                    finally:
                        with state_lock:
                            active_shards -= 1
                if fn_name == "index_b3_dse_merge_remote":
                    with state_lock:
                        merge_seen_after_shards = active_shards == 0
                    return {"stage": "B3_DSE_MERGE", "container_wall_seconds": 2.5}
                raise AssertionError(f"Unexpected remote call: {fn_name}")

            hw.app.remote_calls.clear()
            hw.app.run_calls = 0
            hw.app._running_app = None
            hw.app.remote_handler = _concurrent_handler

            with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                res = hw.run_heaven_mode(
                    mode="index-b3",
                    policy_path=policy_path,
                    ledger_path=ledger_path,
                    cache_dir=cache_dir,
                    out_path=out_path,
                    num_shards=8,
                    timeout_s=1800,
                )

            self.assertEqual(hw.app.run_calls, 1)
            self.assertGreaterEqual(max_active_shards, 2)
            self.assertLessEqual(max_active_shards, 4)
            self.assertTrue(merge_seen_after_shards)
            self.assertEqual([s["shard_index"] for s in res["shards"]], list(range(8)))

            merge_calls = [c for c in hw.app.remote_calls if c[0] == "index_b3_dse_merge_remote"]
            self.assertEqual(len(merge_calls), 1)
            self.assertLessEqual(merge_calls[0][1]["timeout"], 600)

            ledger_summary = hc.load_or_init_ledger(ledger_path)
            self.assertEqual(len(ledger_summary["entries"]), 9)
            self.assertEqual(ledger_summary["active_jobs"], 0)
            self.assertEqual(ledger_summary["completed_jobs"], 9)
            self.assertEqual(ledger_summary["active_reserved_usd"], 0.0)
            merge_entries = [e for e in ledger_summary["entries"] if "-merge-" in e["job_id"]]
            self.assertEqual(len(merge_entries), 1)
            self.assertLessEqual(merge_entries[0]["timeout_seconds"], 600)

            # Verify B1 (2 shards) and B4 (4 shards) also dispatch in parallel and clamp merge timeout <= 600s.
            for mode_name, n_sh, shard_fn, merge_fn in (
                ("index-b1", 2, "index_b1_dla_shard_remote", "index_b1_dla_merge_remote"),
                ("index-b4", 4, "index_b4_colqwen_shard_remote", "index_b4_colqwen_merge_remote"),
            ):
                mode_ledger = tmp_dir / f"{mode_name}-ledger.json"
                hw.app.remote_calls.clear()
                hw.app.remote_handler = lambda fn, opts, payload: {
                    "shard_index": payload.get("shard_index"),
                    "container_wall_seconds": 1.0,
                }
                with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                    mode_res = hw.run_heaven_mode(
                        mode=mode_name,
                        policy_path=policy_path,
                        ledger_path=mode_ledger,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / f"{mode_name}.json",
                        num_shards=n_sh,
                        timeout_s=1800,
                    )
                self.assertEqual([s["shard_index"] for s in mode_res["shards"]], list(range(n_sh)))
                mode_merges = [c for c in hw.app.remote_calls if c[0] == merge_fn]
                self.assertEqual(len(mode_merges), 1)
                self.assertLessEqual(mode_merges[0][1]["timeout"], 600)
                mode_shards = [c for c in hw.app.remote_calls if c[0] == shard_fn]
                self.assertEqual(len(mode_shards), n_sh)

            # 3. If shard 2 fails fast while shard 0 sleeps longer, queued wave-2 shards MUST be cancelled
            #    immediately, merge MUST NOT run, and all started shards reconcile cleanly (active_jobs == 0).
            fail_ledger = tmp_dir / "fail-ledger.json"

            def _failing_shard_handler(fn_name: str, opts: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
                if fn_name == "index_b3_dse_merge_remote":
                    raise AssertionError("Merge must not execute after shard failure")
                if int(payload["shard_index"]) == 2:
                    raise RuntimeError("simulated_shard_failure")
                time.sleep(0.15)
                return {"shard_index": payload["shard_index"], "container_wall_seconds": 1.0}

            hw.app.remote_calls.clear()
            hw.app.remote_handler = _failing_shard_handler
            with mock.patch.dict(hw.hc.FROZEN_INPUT_SHA256, {"cohort.json": hashlib.sha256(cohort_bytes).hexdigest()}):
                with self.assertRaisesRegex(RuntimeError, "simulated_shard_failure"):
                    hw.run_heaven_mode(
                        mode="index-b3",
                        policy_path=policy_path,
                        ledger_path=fail_ledger,
                        cache_dir=cache_dir,
                        out_path=tmp_dir / "b3-fail.json",
                        num_shards=8,
                        timeout_s=1800,
                    )
            self.assertEqual([c for c in hw.app.remote_calls if c[0] == "index_b3_dse_merge_remote"], [])
            wave2_calls = [
                c
                for c in hw.app.remote_calls
                if c[0] == "index_b3_dse_shard_remote" and int(c[2][0]["shard_index"]) >= 4
            ]
            self.assertEqual(wave2_calls, [], f"Queued wave-2 shards should be cancelled: {wave2_calls}")
            fail_summary = hc.load_or_init_ledger(fail_ledger)
            self.assertEqual(fail_summary["active_jobs"], 0)
            self.assertGreaterEqual(fail_summary["timeout_or_cancelled_jobs"], 1)
            self.assertFalse(
                any(
                    any(f"-shard-{idx}-" in e["job_id"] for idx in range(4, 8))
                    for e in fail_summary["entries"]
                )
            )

    def test_shard_remote_idempotent_resume_skips_reencoding_for_b1_b3_b4(self) -> None:
        hw = _import_worker_with_stub("modal_heaven_worker.py", is_local=False)
        pages = [
            {
                "page_id": f"pid_{i:04d}",
                "document_id": f"doc{i // 100:02d}",
                "page_number": (i % 100) + 1,
            }
            for i in range(hc.PAGE_COUNT)
        ]

        class _SpyVol:
            def __init__(self) -> None:
                self.reloads = 0
                self.commits = 0

            def reload(self) -> None:
                self.reloads += 1

            def commit(self) -> None:
                self.commits += 1

        with tempfile.TemporaryDirectory() as tmp:
            jev_base = Path(tmp) / "jev_base"
            b1_dir = jev_base / "shards" / "b1_dla"
            b3_dir = jev_base / "benchmark" / hw.DEFAULT_DATASET_DIR / "shards_dse"
            b4_dir = jev_base / "benchmark" / hw.DEFAULT_DATASET_DIR / "shards_colqwen25"
            b1_dir.mkdir(parents=True, exist_ok=True)
            b3_dir.mkdir(parents=True, exist_ok=True)
            b4_dir.mkdir(parents=True, exist_ok=True)

            specs = [
                ("b1", hw.index_b1_dla_shard_remote, 2, 1, b1_dir / "shard_01.json", b1_dir / "shard_01.meta.json"),
                ("b3", hw.index_b3_dse_shard_remote, 8, 3, b3_dir / "shard_03_of_08.pt", b3_dir / "shard_03_of_08.meta.json"),
                ("b4", hw.index_b4_colqwen_shard_remote, 4, 2, b4_dir / "shard_02_of_04.pt", b4_dir / "shard_02_of_04.meta.json"),
            ]

            for label, fn, n_shards, s_idx, shard_path, meta_path in specs:
                start, stop = hw.plan_sharded_ranges(hc.PAGE_COUNT, n_shards)[s_idx]
                shard_pages = hw._slice_sorted_cohort_pages(pages, start, stop)
                expected_files = [f"{r['document_id']}_{r['page_number']}.png" for r in shard_pages]
                shard_path.write_bytes(f"artifact-{label}".encode("utf-8"))
                meta_payload = {
                    "schema_version": hw.SCHEMA_VERSION,
                    "qrels_read": False,
                    "shard_index": s_idx,
                    "num_shards": n_shards,
                    "start": start,
                    "stop": stop,
                    "page_count": stop - start,
                    "filenames": expected_files,
                    "shard_size_bytes": shard_path.stat().st_size,
                    "layout_keys": stop - start,
                    "shape": [stop - start, 1536],
                    "max_tokens": 712,
                }
                meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")

                spy_vol = _SpyVol()
                with (
                    mock.patch.dict(sys.modules, {"torch": None}),
                    mock.patch.object(hw, "JEV_BENCHMARK_BASE", str(jev_base)),
                    mock.patch.object(hw, "jev_volume", spy_vol),
                    mock.patch.object(hw, "_verify_repo_clean", return_value=hc.HEAVEN_COMMIT),
                    mock.patch.object(
                        hw,
                        "_hydrate_and_pin_hf_repos",
                        side_effect=AssertionError(f"{label} should have resumed without HF staging/encoding"),
                    ),
                ):
                    res = fn(
                        {
                            "pages": pages,
                            "shard_index": s_idx,
                            "num_shards": n_shards,
                            "start": start,
                            "stop": stop,
                        }
                    )
                self.assertEqual(spy_vol.reloads, 1)
                self.assertEqual(spy_vol.commits, 0)
                self.assertTrue(res["resumed_from_volume"])
                self.assertIs(res["qrels_read"], False)
                self.assertEqual(res["shard_index"], s_idx)
                self.assertEqual(res["num_shards"], n_shards)
                self.assertEqual(res["start"], start)
                self.assertEqual(res["stop"], stop)

                # Also verify `_write_shard_meta_receipt` emits a receipt accepted by resume.
                meta_path.unlink()
                hw._write_shard_meta_receipt(
                    shard_path,
                    stage=f"{label.upper()}_SHARD",
                    shard_index=s_idx,
                    num_shards=n_shards,
                    start=start,
                    stop=stop,
                    filenames=expected_files,
                )
                with (
                    mock.patch.dict(sys.modules, {"torch": None}),
                    mock.patch.object(hw, "JEV_BENCHMARK_BASE", str(jev_base)),
                    mock.patch.object(hw, "jev_volume", _SpyVol()),
                    mock.patch.object(hw, "_verify_repo_clean", return_value=hc.HEAVEN_COMMIT),
                    mock.patch.object(
                        hw,
                        "_hydrate_and_pin_hf_repos",
                        side_effect=AssertionError(f"{label} receipt written by _write_shard_meta_receipt should resume"),
                    ),
                ):
                    res2 = fn(
                        {
                            "pages": pages,
                            "shard_index": s_idx,
                            "num_shards": n_shards,
                            "start": start,
                            "stop": stop,
                        }
                    )
                self.assertTrue(res2["resumed_from_volume"])

                # Tampered metadata (wrong num_shards) must NOT resume and must fall through to encoding path.
                bad_meta = dict(meta_payload, num_shards=n_shards + 1)
                meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
                fake_torch = types.ModuleType("torch")
                fake_torch.cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None)
                with (
                    mock.patch.dict(sys.modules, {"torch": fake_torch}),
                    mock.patch.object(hw, "JEV_BENCHMARK_BASE", str(jev_base)),
                    mock.patch.object(hw, "jev_volume", _SpyVol()),
                    mock.patch.object(hw, "_verify_repo_clean", return_value=hc.HEAVEN_COMMIT),
                    mock.patch.object(
                        hw,
                        "_hydrate_and_pin_hf_repos",
                        side_effect=RuntimeError("entered_fresh_encode_path"),
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "entered_fresh_encode_path"):
                        fn(
                            {
                                "pages": pages,
                                "shard_index": s_idx,
                                "num_shards": n_shards,
                                "start": start,
                                "stop": stop,
                            }
                        )


class TestVerifyBundleHelpers(unittest.TestCase):
    def test_verify_bundle_detects_non_null_replay_latency_and_round_half_up_drift(self) -> None:
        from verify_bundle import (
            check_non_live_latency_isolation,
            check_readme_round_half_up_consistency,
            fmt_round_half_up,
        )

        # Build minimal non-live isolation fixture using real non-live system keys.
        non_live = ("heaven-batch", "f9-replay-lam08", "static-qwen4b-replay-lam08")
        results_fx: dict[str, object] = {
            "systems": {
                s: {
                    "has_live_latency": False,
                    "live_latency_ms": None,
                    "timing": None,
                    "timing_label": "Không áp dụng (replay)",
                }
                for s in non_live
            },
            "bootstrap_inputs": {
                "per_query_live_ms": {
                    "heaven-online": {"q0": 185.0},
                    "f9-live": {"q0": 2300.0},
                    "static-qwen4b-live": {"q0": 2200.0},
                }
            },
        }
        seals_fx = {s: {"timing": None} for s in non_live}
        scores_fx = {s: {"timing": None} for s in non_live}
        self.assertEqual(check_non_live_latency_isolation(results_fx, seals_fx, scores_fx), [])

        # Injecting non-null live_latency_ms or timing on any replay/batch arm MUST fail.
        bad_results = copy.deepcopy(results_fx)
        bad_results["systems"]["f9-replay-lam08"]["live_latency_ms"] = {"mean_ms": 12.3}  # type: ignore[index]
        self.assertTrue(check_non_live_latency_isolation(bad_results, seals_fx, scores_fx))

        bad_seals = copy.deepcopy(seals_fx)
        bad_seals["heaven-batch"]["timing"] = {"mean_ms": 185.0}
        self.assertTrue(check_non_live_latency_isolation(results_fx, bad_seals, scores_fx))

        bad_scores = copy.deepcopy(scores_fx)
        bad_scores["static-qwen4b-replay-lam08"]["timing"] = {"mean_ms": 2200.0}
        self.assertTrue(check_non_live_latency_isolation(results_fx, seals_fx, bad_scores))

        bad_boot = copy.deepcopy(results_fx)
        bad_boot["bootstrap_inputs"]["per_query_live_ms"]["f9-replay-lam08"] = {"q0": 100.0}  # type: ignore[index]
        self.assertTrue(check_non_live_latency_isolation(bad_boot, seals_fx, scores_fx))

        # Verify ROUND_HALF_UP table-cell audit on real evidence JSONs + real README.md.
        real_res = json.loads(
            (EVIDENCE_DIR / "test172-comparison-results.json").read_text(encoding="utf-8")
        )
        real_ledger = json.loads((EVIDENCE_DIR / "budget-ledger.json").read_text(encoding="utf-8"))
        real_idx = json.loads(
            (EVIDENCE_DIR / "heaven-index-report.json").read_text(encoding="utf-8")
        )
        real_readme = (EVIDENCE_DIR.parent / "README.md").read_text(encoding="utf-8")

        self.assertEqual(fmt_round_half_up(0.8927852933835945, 4), "0,8928")
        self.assertEqual(fmt_round_half_up(2319.8598009825587, 2), "2.319,86")
        self.assertEqual(fmt_round_half_up(4.422653421684411, 4), "4,4227")

        ok_res = check_readme_round_half_up_consistency(
            real_readme, real_res, real_ledger, real_idx
        )
        self.assertTrue(ok_res["passed"], msg=ok_res)
        self.assertGreaterEqual(ok_res["checked_cell_count"], 80)

        # 1. Single-digit ROUND_HALF_UP drift MUST fail.
        perturbed_md = real_readme.replace("0,8928", "0,8929")
        bad_res = check_readme_round_half_up_consistency(
            perturbed_md, real_res, real_ledger, real_idx
        )
        self.assertFalse(bad_res["passed"])

        # 2. Row-swap between heaven-online and f9-live keeping every number in README MUST fail.
        row_swap_md = real_readme
        h_prefix = "| **`heaven-online`** (`3eea5ca6`) |"
        f_prefix = "| **`f9-live`** (`QPAF+Qwen4B`, $\\lambda=0,9$) |"
        h_line = next(ln for ln in row_swap_md.splitlines() if ln.startswith(h_prefix))
        f_line = next(ln for ln in row_swap_md.splitlines() if ln.startswith(f_prefix))
        h_rest = h_line.split("|", 2)[2]
        f_rest = f_line.split("|", 2)[2]
        swapped_md = row_swap_md.replace(h_line, f"{h_prefix}{f_rest}", 1).replace(
            f_line, f"{f_prefix}{h_rest}", 1
        )
        swap_res = check_readme_round_half_up_consistency(
            swapped_md, real_res, real_ledger, real_idx
        )
        self.assertFalse(swap_res["passed"], msg="Row swap must be detected by table-cell audit")

        # 3. Replacing "Không áp dụng (replay)" on ONE non-live row MUST fail.
        non_live_line = next(
            ln for ln in real_readme.splitlines() if ln.startswith("| `f9-replay-lam08`")
        )
        tampered_non_live = non_live_line.replace("Không áp dụng (replay)", "2.205,02", 1)
        replay_tamper_md = real_readme.replace(non_live_line, tampered_non_live, 1)
        replay_res = check_readme_round_half_up_consistency(
            replay_tamper_md, real_res, real_ledger, real_idx
        )
        self.assertFalse(
            replay_res["passed"], msg="Single non-live replay row leak must be detected"
        )

        # 4. Perturbing a W/T/L count (Table 2A/2B) or Table 3 pool recall MUST fail.
        wtl_tamper_md = real_readme.replace("(`41/114/17`)", "(`42/113/17`)", 1)
        self.assertFalse(
            check_readme_round_half_up_consistency(
                wtl_tamper_md, real_res, real_ledger, real_idx
            )["passed"]
        )
        pool_tamper_md = real_readme.replace(
            "| `heaven_online_stage1_top200` | `heaven-online` (`Stage-1` sau VS-Page + DSE) | `200,00` `[200; 200]` | **`98,84%`** |",
            "| `heaven_online_stage1_top200` | `heaven-online` (`Stage-1` sau VS-Page + DSE) | `200,00` `[200; 200]` | **`98,85%`** |",
            1,
        )
        self.assertFalse(
            check_readme_round_half_up_consistency(
                pool_tamper_md, real_res, real_ledger, real_idx
            )["passed"]
        )

        # 5. Layer 1/2 cost table cell drift MUST fail.
        cost_tamper_md = real_readme.replace("`$1,38843`", "`$1,38844`", 1)
        self.assertFalse(
            check_readme_round_half_up_consistency(
                cost_tamper_md, real_res, real_ledger, real_idx
            )["passed"]
        )

    def test_verify_bundle_recomputes_bootstrap_from_self_contained_inputs_without_cache(
        self,
    ) -> None:
        from verify_bundle import check_metrics_and_bootstrap_recomputation

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_ev = Path(tmpdir) / "evidence"
            tmp_ev.mkdir(parents=True, exist_ok=True)
            needed = [
                "test172-comparison-results.json",
                *(f"{s}-seal.json" for s in he.SYSTEM_SPECS),
                *(f"{s}-score.json" for s in he.SYSTEM_SPECS),
            ]
            for fname in needed:
                shutil.copy2(EVIDENCE_DIR / fname, tmp_ev / fname)

            ok = check_metrics_and_bootstrap_recomputation(tmp_ev)
            self.assertTrue(ok["passed"], msg=ok)
            self.assertLessEqual(ok["max_recompute_diff"], 1e-12)

            tampered = json.loads(
                (tmp_ev / "test172-comparison-results.json").read_text(encoding="utf-8")
            )
            tampered["quality_contrasts"]["f9_live_minus_heaven_online"]["metrics"]["ndcg@10"][
                "ci95_low"
            ] += 1e-6
            (tmp_ev / "test172-comparison-results.json").write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            bad = check_metrics_and_bootstrap_recomputation(tmp_ev)
            self.assertFalse(bad["passed"])
            self.assertGreater(bad["max_recompute_diff"], 1e-7)

            # Check 4 metadata completeness: tampered seal_rankings_sha256 or score scope MUST fail.
            shutil.copy2(
                EVIDENCE_DIR / "test172-comparison-results.json",
                tmp_ev / "test172-comparison-results.json",
            )
            bad_seal_sha = json.loads(
                (tmp_ev / "test172-comparison-results.json").read_text(encoding="utf-8")
            )
            bad_seal_sha["systems"]["f9-live"]["seal_rankings_sha256"] = "0" * 64
            (tmp_ev / "test172-comparison-results.json").write_text(
                json.dumps(bad_seal_sha), encoding="utf-8"
            )
            self.assertFalse(check_metrics_and_bootstrap_recomputation(tmp_ev)["passed"])

            shutil.copy2(
                EVIDENCE_DIR / "test172-comparison-results.json",
                tmp_ev / "test172-comparison-results.json",
            )
            bad_score = json.loads((tmp_ev / "f9-live-score.json").read_text(encoding="utf-8"))
            bad_score["ranking_scope"] = "pool_only"
            (tmp_ev / "f9-live-score.json").write_text(json.dumps(bad_score), encoding="utf-8")
            self.assertFalse(check_metrics_and_bootstrap_recomputation(tmp_ev)["passed"])

    def test_verify_bundle_check_hashes_does_not_mutate_verification_json(self) -> None:
        import verify_bundle as vb

        ev_fake = Path("/tmp/fake_ev")
        self.assertEqual(
            vb.resolve_verification_out_path(ev_fake, check_hashes=False, out_path=None),
            ev_fake / "verification.json",
        )
        self.assertIsNone(
            vb.resolve_verification_out_path(ev_fake, check_hashes=True, out_path=None)
        )
        custom_out = Path("/tmp/custom_verif.json")
        self.assertEqual(
            vb.resolve_verification_out_path(ev_fake, check_hashes=True, out_path=custom_out),
            custom_out,
        )

        # Mutually exclusive flags check.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            vb.main(["--write-hashes", "--check-hashes"])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            task_dir = root / vb.TASK_REL
            ev_dir = task_dir / "evidence"
            (task_dir / "superpowers").mkdir(parents=True, exist_ok=True)
            ev_dir.mkdir(parents=True, exist_ok=True)
            (task_dir / "superpowers" / "spec.md").write_text("# spec\n", encoding="utf-8")
            (task_dir / "README.md").write_text("# report\n", encoding="utf-8")
            verif_path = ev_dir / "verification.json"
            verif_bytes = (
                json.dumps({"overall_passed": True, "schema_version": "1.0"}, indent=2) + "\n"
            ).encode("utf-8")
            verif_path.write_bytes(verif_bytes)
            before_mtime_ns = verif_path.stat().st_mtime_ns

            tracked = {
                f"{vb.TASK_REL}/README.md",
                f"{vb.TASK_REL}/evidence/hashes.json",
                f"{vb.TASK_REL}/evidence/verification.json",
                f"{vb.TASK_REL}/superpowers/spec.md",
            }
            hashes_payload = {
                rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
                for rel in sorted(tracked)
                if not rel.endswith("/hashes.json")
            }
            (ev_dir / "hashes.json").write_text(
                json.dumps(hashes_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            pass_stub = lambda *args, **kwargs: {"passed": True}
            with (
                mock.patch.object(vb, "find_worktree_root", return_value=root),
                mock.patch.object(vb, "EVIDENCE_DIR", ev_dir),
                mock.patch.object(vb, "_list_task_files_git", return_value=tracked),
                mock.patch.object(vb, "check_unit_tests", side_effect=pass_stub),
                mock.patch.object(vb, "check_seals_and_parity", side_effect=pass_stub),
                mock.patch.object(vb, "check_schema_pins_and_hygiene", side_effect=pass_stub),
                mock.patch.object(
                    vb, "check_metrics_and_bootstrap_recomputation", side_effect=pass_stub
                ),
                mock.patch.object(vb, "check_budget_ledger", side_effect=pass_stub),
                mock.patch.object(vb, "check_git_hygiene", side_effect=pass_stub),
                mock.patch.object(vb, "check_markdown_links_and_tables", side_effect=pass_stub),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = vb.main(["--check-hashes"])

            self.assertEqual(rc, 0)
            self.assertEqual(verif_path.read_bytes(), verif_bytes)
            self.assertEqual(verif_path.stat().st_mtime_ns, before_mtime_ns)

            # Clean failure handling on --write-hashes when post-write strict_links fails:
            # neither passing verification.json nor hashes.json may remain on disk.
            with (
                mock.patch.object(vb, "find_worktree_root", return_value=root),
                mock.patch.object(vb, "EVIDENCE_DIR", ev_dir),
                mock.patch.object(vb, "_list_task_files_git", return_value=tracked),
                mock.patch.object(vb, "check_unit_tests", side_effect=pass_stub),
                mock.patch.object(vb, "check_seals_and_parity", side_effect=pass_stub),
                mock.patch.object(vb, "check_schema_pins_and_hygiene", side_effect=pass_stub),
                mock.patch.object(
                    vb, "check_metrics_and_bootstrap_recomputation", side_effect=pass_stub
                ),
                mock.patch.object(vb, "check_budget_ledger", side_effect=pass_stub),
                mock.patch.object(vb, "check_git_hygiene", side_effect=pass_stub),
                mock.patch.object(
                    vb,
                    "check_markdown_links_and_tables",
                    side_effect=[{"passed": True}, {"passed": False, "broken": ["verification.json"]}],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                fail_rc = vb.main(["--write-hashes"])
            self.assertEqual(fail_rc, 1)
            self.assertFalse(verif_path.exists())
            self.assertFalse((ev_dir / "hashes.json").exists())

    def test_verify_bundle_detects_user_path_leaks_and_ledger_mismatch(self) -> None:
        from verify_bundle import check_budget_ledger, scan_user_path_leaks

        self.assertEqual(scan_user_path_leaks("<WORKTREE_ROOT>/docs/reports/README.md"), [])
        self.assertEqual(scan_user_path_leaks("<CACHE_DIR>/cohort.json"), [])

        alice_posix = "C:/" + "Users/" + "alice/foo"
        alice_win = "C:\\" + "Users\\" + "alice\\bar"
        home_lin = "/home/" + "alice/baz"
        user_tok = "dir_" + "lan" + "ph_test"
        self.assertTrue(scan_user_path_leaks(alice_posix))
        self.assertTrue(scan_user_path_leaks(alice_win))
        self.assertTrue(scan_user_path_leaks(home_lin))
        self.assertTrue(scan_user_path_leaks(user_tok))

        with tempfile.TemporaryDirectory() as tmpdir:
            ev_dir = Path(tmpdir)
            for fname in ("budget-ledger.json", "heaven-index-report.json"):
                shutil.copy2(EVIDENCE_DIR / fname, ev_dir / fname)

            ok = check_budget_ledger(ev_dir)
            self.assertTrue(ok["passed"], msg=ok)

            # 1. Perturb entry billed_usd != billed_gpu_seconds * 0.000206 -> MUST fail.
            bad_rate = json.loads((ev_dir / "budget-ledger.json").read_text(encoding="utf-8"))
            bad_rate["entries"][0]["billed_usd"] += 1e-5
            (ev_dir / "budget-ledger.json").write_text(json.dumps(bad_rate), encoding="utf-8")
            self.assertFalse(check_budget_ledger(ev_dir)["passed"])

            # 2. Non-zero active_reserved_usd -> MUST fail.
            bad_res = json.loads((EVIDENCE_DIR / "budget-ledger.json").read_text(encoding="utf-8"))
            shutil.copy2(EVIDENCE_DIR / "budget-ledger.json", ev_dir / "budget-ledger.json")
            bad_res = json.loads((ev_dir / "budget-ledger.json").read_text(encoding="utf-8"))
            bad_res["active_reserved_usd"] = 0.25
            (ev_dir / "budget-ledger.json").write_text(json.dumps(bad_res), encoding="utf-8")
            self.assertFalse(check_budget_ledger(ev_dir)["passed"])

            # 3. Offline index report total mismatch -> MUST fail.
            shutil.copy2(EVIDENCE_DIR / "budget-ledger.json", ev_dir / "budget-ledger.json")
            bad_idx = json.loads(
                (ev_dir / "heaven-index-report.json").read_text(encoding="utf-8")
            )
            bad_idx["total_offline_index_usd"] += 0.05
            (ev_dir / "heaven-index-report.json").write_text(
                json.dumps(bad_idx), encoding="utf-8"
            )
            self.assertFalse(check_budget_ledger(ev_dir)["passed"])

    def test_verify_bundle_check_unit_tests_skip_guard(self) -> None:
        import verify_bundle as vb

        def _fake_proc(out: str, rc: int = 0) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(["python"], rc, stdout=out, stderr="")

        # Fresh clone (neither .venv nor gitignored Phase-1 raw inputs present):
        # heaven(1), router(1), phase1_ablation(1) allowed; multiseed/baseline_external require 0.
        with (
            mock.patch.object(vb, "find_ancestor_path", return_value=None),
            mock.patch.object(
                vb,
                "_run_cmd",
                side_effect=[
                    _fake_proc("Ran 41 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 23 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 20 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 22 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 12 tests in 1.0s\n\nOK\n"),
                ],
            ),
        ):
            fresh_res = vb.check_unit_tests(REPO_ROOT)
        self.assertTrue(fresh_res["passed"], msg=fresh_res)
        self.assertEqual(fresh_res["suites"]["heaven"]["skipped_tests"], 1)
        self.assertEqual(fresh_res["suites"]["router"]["skipped_tests"], 1)
        self.assertEqual(fresh_res["suites"]["phase1_ablation"]["skipped_tests"], 1)

        # When .venv and Phase-1 inputs ARE present, even 1 skip in heaven/router/phase1 MUST fail.
        with (
            mock.patch.object(vb, "find_ancestor_path", return_value=Path("/fake/path")),
            mock.patch.object(
                vb,
                "_run_cmd",
                side_effect=[
                    _fake_proc("Ran 41 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 23 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 20 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 22 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 12 tests in 1.0s\n\nOK\n"),
                ],
            ),
        ):
            present_skip_res = vb.check_unit_tests(REPO_ROOT)
        self.assertFalse(present_skip_res["passed"])
        self.assertFalse(present_skip_res["suites"]["heaven"]["passed"])
        self.assertFalse(present_skip_res["suites"]["phase1_ablation"]["passed"])

        # Any skip on multiseed MUST fail even in a fresh clone without .venv/raw inputs.
        with (
            mock.patch.object(vb, "find_ancestor_path", return_value=None),
            mock.patch.object(
                vb,
                "_run_cmd",
                side_effect=[
                    _fake_proc("Ran 41 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 23 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 20 tests in 1.0s\n\nOK (skipped=1)\n"),
                    _fake_proc("Ran 22 tests in 1.0s\n\nOK\n"),
                    _fake_proc("Ran 12 tests in 1.0s\n\nOK\n"),
                ],
            ),
        ):
            ms_skip_res = vb.check_unit_tests(REPO_ROOT)
        self.assertFalse(ms_skip_res["passed"])
        self.assertFalse(ms_skip_res["suites"]["multiseed"]["passed"])


if __name__ == "__main__":
    unittest.main()
