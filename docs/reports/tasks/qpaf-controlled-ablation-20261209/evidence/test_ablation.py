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


if __name__ == "__main__":
    unittest.main()
