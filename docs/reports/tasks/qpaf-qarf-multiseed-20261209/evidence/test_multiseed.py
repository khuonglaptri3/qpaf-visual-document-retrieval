"""TDD test suite for Mục 3 multi-seed QPAF vs QARF vs trained static ablation."""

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

from audit_confirmation import (  # noqa: E402
    CONFIRMATION_SPECS,
    FORBIDDEN_FIELDS,
    LIVE_CS_SPEC,
    _read_parquet_allow_listed_rows,
    assert_label_free_hf_path,
    build_hf_resolve_url,
    build_hf_tree_url,
    load_prior_references,
    normalize_doc_stem,
    normalize_query_text,
    run_overlap_audit,
    sanitize_corpus_rows,
    sanitize_query_rows,
    token_jaccard,
)


def _assert_no_forbidden_keys(obj: object) -> None:
    """Recursively verify no dict anywhere in `obj` contains forbidden schema fields."""
    if isinstance(obj, dict):
        overlap = set(obj.keys()) & FORBIDDEN_FIELDS
        if overlap:
            raise AssertionError(f"Found forbidden keys in payload: {sorted(overlap)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


class TestAuditConfirmation(unittest.TestCase):
    """Task 1: Strict allow-list sanitization and label-free overlap auditing."""

    def test_allow_list_strips_forbidden_v2_and_v3_columns(self) -> None:
        v2_no_lang_rows = [
            {
                "query-id": "bio_q1",
                "query": "What pathway regulates insulin secretion?",
                "gpt-4o-reasoning": "Should not leak",
                "answer": "PI3K/Akt",
                "summary": "Lecture summary leak",
                "is-answerable": True,
            },
            {
                "query-id": "bio_q2",
                "query": "Which enzyme catalyzes glycolysis step one?",
                "gpt-4o-reasoning": "More reasoning",
                "answer": "Hexokinase",
            },
        ]
        bio_clean = sanitize_query_rows(v2_no_lang_rows, version="v2")
        self.assertEqual(
            bio_clean,
            [
                {
                    "query_id": "bio_q1",
                    "query": "What pathway regulates insulin secretion?",
                    "language": "english",
                },
                {
                    "query_id": "bio_q2",
                    "query": "Which enzyme catalyzes glycolysis step one?",
                    "language": "english",
                },
            ],
        )
        for row in bio_clean:
            self.assertEqual(set(row.keys()), {"query_id", "query", "language"})
        _assert_no_forbidden_keys(bio_clean)

        v2_with_lang_rows = [
            {
                "query-id": "esg_en",
                "query": "What is Scope 1 emission intensity?",
                "language": "English",
                "gpt-4o-reasoning": "Forbidden",
            },
            {
                "query-id": "esg_fr",
                "query": "Quelle est l'intensité carbone ?",
                "language": "french",
                "gpt-4o-reasoning": "Forbidden FR",
            },
        ]
        esg_clean = sanitize_query_rows(v2_with_lang_rows, version="v2")
        self.assertEqual(len(esg_clean), 1)
        self.assertEqual(esg_clean[0]["query_id"], "esg_en")
        self.assertEqual(esg_clean[0]["language"], "english")
        _assert_no_forbidden_keys(esg_clean)

        v3_rows = [
            {
                "query_id": "fin_1",
                "query": "What was net interest income in 2024?",
                "language": "english",
                "raw_answers": ["$55B"],
                "answer": "$55B",
                "query_types": ["numerical"],
                "query_format": "short",
                "content_type": "table",
                "query_generator": "synthetic",
                "bounding_boxes": [[0, 0, 10, 10]],
            },
            {
                "query_id": "fin_1",
                "query": "Quel était le revenu net d'intérêts en 2024 ?",
                "language": "french",
                "raw_answers": ["55 G$"],
                "answer": "55 G$",
            },
        ]
        fin_clean = sanitize_query_rows(v3_rows, version="v3")
        self.assertEqual(
            fin_clean,
            [
                {
                    "query_id": "fin_1",
                    "query": "What was net interest income in 2024?",
                    "language": "english",
                }
            ],
        )
        self.assertEqual(set(fin_clean[0].keys()), {"query_id", "query", "language"})
        _assert_no_forbidden_keys(fin_clean)

        v2_img_bytes = b"\x89PNG-synthetic-v2-page-bytes"
        v3_img_bytes = b"\x89PNG-synthetic-v3-page-bytes"
        v2_corpus = sanitize_corpus_rows(
            [
                {
                    "corpus-id": "p_bio_1",
                    "doc-id": "Lecture_01.pdf",
                    "image": {"bytes": v2_img_bytes, "path": "p1.png"},
                    "summary": "Must be stripped",
                    "answer": "Must be stripped",
                }
            ],
            version="v2",
        )
        v3_corpus = sanitize_corpus_rows(
            [
                {
                    "corpus_id": "p_fin_1",
                    "doc_id": "bank_2024",
                    "image": v3_img_bytes,
                    "markdown": "# Bank 2024",
                    "bounding_boxes": [],
                }
            ],
            version="v3",
        )
        self.assertEqual(
            v2_corpus,
            [
                {
                    "corpus_id": "p_bio_1",
                    "doc_id": "Lecture_01.pdf",
                    "image_sha256": hashlib.sha256(v2_img_bytes).hexdigest(),
                }
            ],
        )
        self.assertEqual(
            v3_corpus,
            [
                {
                    "corpus_id": "p_fin_1",
                    "doc_id": "bank_2024",
                    "image_sha256": hashlib.sha256(v3_img_bytes).hexdigest(),
                }
            ],
        )
        for row in [*v2_corpus, *v3_corpus]:
            self.assertEqual(set(row.keys()), {"corpus_id", "doc_id", "image_sha256"})
            self.assertNotIn("image", row)
            self.assertNotIn("markdown", row)
        _assert_no_forbidden_keys(v2_corpus)
        _assert_no_forbidden_keys(v3_corpus)

        with self.assertRaises(ValueError):
            sanitize_query_rows([{"query_id": " ", "query": "Valid?", "language": "english"}], version="v3")
        with self.assertRaises(ValueError):
            sanitize_corpus_rows(
                [{"corpus-id": "p1", "doc-id": "d1", "image": {"bytes": b""}}],
                version="v2",
            )

    def test_overlap_vs_prior_excludes_from_confirmation_only(self) -> None:
        self.assertEqual(
            set(CONFIRMATION_SPECS.keys()),
            {"finance_en", "biomedical", "esg", "economics"},
        )
        self.assertEqual(LIVE_CS_SPEC["repo_id"], "vidore/vidore_v3_computer_science")

        shared_prior_img_hash = hashlib.sha256(b"prior-vidoseek-page-image").hexdigest()
        confirmation_corpora = {
            "finance_en": [
                {"corpus_id": "fin_p1", "doc_id": "Shared_Report.pdf", "image_sha256": "h_fin_1"},
                {"corpus_id": "fin_p2", "doc_id": "Shared_Report.pdf", "image_sha256": "h_fin_2"},
                {"corpus_id": "fin_p3", "doc_id": "Clean_Finance_Doc", "image_sha256": "h_fin_3"},
            ],
            "biomedical": [
                {"corpus_id": "bio_p1", "doc_id": "Bio_Img_Clone", "image_sha256": shared_prior_img_hash},
                {"corpus_id": "bio_p2", "doc_id": "Clean_Bio_Doc", "image_sha256": "h_bio_2"},
            ],
            "esg": [
                {"corpus_id": "esg_p1", "doc_id": "Clean_ESG_Doc", "image_sha256": "h_esg_1"},
            ],
            "economics": [
                {"corpus_id": "eco_p1", "doc_id": "Clean_Econ_Doc", "image_sha256": "h_eco_1"},
            ],
        }
        confirmation_queries = {
            "finance_en": [
                {
                    "query_id": "fq_keep",
                    "query": "What was Wells Fargo CET1 capital ratio in 2024?",
                    "language": "english",
                },
                {
                    "query_id": "fq_short_reordered",
                    "query": "growth revenue total",
                    "language": "english",
                },
            ],
            "biomedical": [
                {
                    "query_id": "bq_exact_prior",
                    "query": "  How does   ATP synthase generate energy?! ",
                    "language": "english",
                },
                {
                    "query_id": "bq_keep",
                    "query": "Which receptor mediates synaptic plasticity in CA1?",
                    "language": "english",
                },
            ],
            "esg": [
                {
                    "query_id": "eq_jaccard_prior",
                    "query": "What are the main advantages of using balanced binary search trees today?",
                    "language": "english",
                },
                {
                    "query_id": "eq_near_miss_below_085",
                    "query": "What are the main advantages of using balanced binary search trees in production databases?",
                    "language": "english",
                },
                {
                    "query_id": "eq_keep",
                    "query": "What target year is stated for net zero Scope 2 emissions?",
                    "language": "english",
                },
            ],
            "economics": [
                {
                    "query_id": "ecq_keep",
                    "query": "How did central bank policy rates evolve during 2023?",
                    "language": "english",
                }
            ],
        }
        prior_references = {
            "vidoseek": {
                "available": True,
                "doc_ids": ["shared-report", "vidoseek_only_doc"],
                "queries": ["total revenue growth", "What is the chart trend in Q4?"],
                "image_sha256s": [shared_prior_img_hash],
                "image_sha256_checked": True,
                "source": "synthetic-vidoseek",
            },
            "phase1_vidore": {
                "available": True,
                "doc_ids": ["hr_doc_1"],
                "queries": ["How does ATP synthase generate energy"],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": "synthetic-phase1-vidore",
            },
            "live_cs": {
                "available": True,
                "doc_ids": ["cs_book_1"],
                "queries": [
                    "What are the main advantages of using balanced binary search trees"
                ],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": "synthetic-live-cs",
            },
            "vimdoc": {
                "available": False,
                "doc_ids": [],
                "queries": [],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": "absent",
            },
        }

        # Verify Jaccard boundary on the synthetic 12-vs-11-token query (11/12 = 0.9167 >= 0.85)
        # and the 14-vs-11-token near-miss (11/14 = 0.7857 < 0.85).
        self.assertGreaterEqual(
            token_jaccard(
                confirmation_queries["esg"][0]["query"],
                prior_references["live_cs"]["queries"][0],
            ),
            0.85,
        )
        self.assertLess(
            token_jaccard(
                confirmation_queries["esg"][1]["query"],
                prior_references["live_cs"]["queries"][0],
            ),
            0.85,
        )
        self.assertNotEqual(
            normalize_query_text("growth revenue total"),
            normalize_query_text("total revenue growth"),
        )
        self.assertEqual(
            normalize_doc_stem("Shared_Report.pdf"),
            normalize_doc_stem("shared-report"),
        )

        audit, manifest = run_overlap_audit(
            confirmation_corpora,
            confirmation_queries,
            prior_references,
        )
        self.assertFalse(audit["qrels_read"])
        self.assertFalse(manifest["qrels_read"])
        _assert_no_forbidden_keys(audit)
        _assert_no_forbidden_keys(manifest)

        # Excluded docs and pages strictly in colliding confirmation subsets.
        self.assertEqual(audit["excluded_doc_ids"]["finance_en"], ["Shared_Report.pdf"])
        self.assertEqual(audit["excluded_page_ids"]["finance_en"], ["fin_p1", "fin_p2"])
        self.assertEqual(audit["excluded_doc_ids"]["biomedical"], ["Bio_Img_Clone"])
        self.assertEqual(audit["excluded_page_ids"]["biomedical"], ["bio_p1"])
        self.assertEqual(audit["excluded_doc_ids"]["esg"], [])
        self.assertEqual(audit["excluded_doc_ids"]["economics"], [])

        # Excluded queries vs kept queries (short <4-token non-exact query must NOT be false-flagged).
        self.assertEqual(audit["excluded_query_ids"]["finance_en"], [])
        self.assertEqual(audit["excluded_query_ids"]["biomedical"], ["bq_exact_prior"])
        self.assertEqual(audit["excluded_query_ids"]["esg"], ["eq_jaccard_prior"])
        self.assertEqual(audit["excluded_query_ids"]["economics"], [])

        # Prior sets were not mutated and audit_scope records exact coverage.
        self.assertEqual(prior_references["vidoseek"]["doc_ids"], ["shared-report", "vidoseek_only_doc"])
        self.assertTrue(audit["audit_scope"]["vidoseek"]["available"])
        self.assertTrue(audit["audit_scope"]["vidoseek"]["image_sha256_checked"])
        self.assertFalse(audit["audit_scope"]["phase1_vidore"]["image_sha256_checked"])
        self.assertFalse(audit["audit_scope"]["vimdoc"]["available"])

        # Locked manifest drops excluded docs/pages/queries while preserving kept ones.
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["finance_en"]["queries"]],
            ["fq_keep", "fq_short_reordered"],
        )
        self.assertEqual(manifest["subsets"]["finance_en"]["raw_doc_count"], 2)
        self.assertEqual(manifest["subsets"]["finance_en"]["locked_doc_count"], 1)
        self.assertEqual(manifest["subsets"]["finance_en"]["raw_page_count"], 3)
        self.assertEqual(manifest["subsets"]["finance_en"]["locked_page_count"], 1)
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["biomedical"]["queries"]],
            ["bq_keep"],
        )
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["esg"]["queries"]],
            ["eq_keep", "eq_near_miss_below_085"],
        )
        self.assertEqual(manifest["total_locked_queries"], 6)

    def test_overlap_between_two_confirmation_subsets_excludes_from_both(self) -> None:
        shared_conf_img = hashlib.sha256(b"shared-between-finance-and-economics").hexdigest()
        confirmation_corpora = {
            "finance_en": [
                {"corpus_id": "fp1", "doc_id": "Fin_Clone_Doc", "image_sha256": shared_conf_img},
                {"corpus_id": "fp2", "doc_id": "Fin_Unique_Doc", "image_sha256": "h_fin_unique"},
            ],
            "biomedical": [
                {"corpus_id": "bp1", "doc_id": "Shared_Report_2024.pdf", "image_sha256": "h_bio_1"},
                {"corpus_id": "bp2", "doc_id": "Bio_Unique_Doc", "image_sha256": "h_bio_2"},
            ],
            "esg": [
                {"corpus_id": "ep1", "doc_id": "shared-report-2024", "image_sha256": "h_esg_1"},
                {"corpus_id": "ep2", "doc_id": "ESG_Unique_Doc", "image_sha256": "h_esg_2"},
            ],
            "economics": [
                {"corpus_id": "ecp1", "doc_id": "Econ_Clone_Doc", "image_sha256": shared_conf_img},
                {"corpus_id": "ecp2", "doc_id": "Econ_Unique_Doc", "image_sha256": "h_econ_unique"},
            ],
        }
        confirmation_queries = {
            "finance_en": [
                {
                    "query_id": "fq_shared",
                    "query": "What is the projected 2030 carbon reduction percentage?",
                    "language": "english",
                },
                {"query_id": "fq_clean", "query": "What was Tier 1 capital in 2024?", "language": "english"},
            ],
            "biomedical": [
                {"query_id": "bq_clean", "query": "Which cell type secretes surfactant?", "language": "english"},
            ],
            "esg": [
                {
                    "query_id": "eq_shared",
                    "query": "What is the projected 2030 carbon reduction percentage",
                    "language": "english",
                },
                {"query_id": "eq_clean", "query": "How many facilities use solar power?", "language": "english"},
            ],
            "economics": [
                {"query_id": "ecq_clean", "query": "What was real GDP growth in Q2?", "language": "english"},
            ],
        }

        audit, manifest = run_overlap_audit(
            confirmation_corpora,
            confirmation_queries,
            prior_references={},
        )

        # Colliding docs removed from BOTH sides of each pair.
        self.assertEqual(audit["excluded_doc_ids"]["finance_en"], ["Fin_Clone_Doc"])
        self.assertEqual(audit["excluded_doc_ids"]["economics"], ["Econ_Clone_Doc"])
        self.assertEqual(audit["excluded_doc_ids"]["biomedical"], ["Shared_Report_2024.pdf"])
        self.assertEqual(audit["excluded_doc_ids"]["esg"], ["shared-report-2024"])

        # Colliding query removed from BOTH finance_en and esg.
        self.assertEqual(audit["excluded_query_ids"]["finance_en"], ["fq_shared"])
        self.assertEqual(audit["excluded_query_ids"]["esg"], ["eq_shared"])

        self.assertGreaterEqual(len(audit["pairwise_confirmation_collisions"]), 3)
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["finance_en"]["queries"]],
            ["fq_clean"],
        )
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["esg"]["queries"]],
            ["eq_clean"],
        )
        self.assertEqual(manifest["total_locked_queries"], 4)

    def test_namespaced_keys_prevent_cross_subset_id_collisions(self) -> None:
        confirmation_corpora = {
            "finance_en": [
                {"corpus_id": "1", "doc_id": "fin_doc_a", "image_sha256": "sha_fin_1"},
            ],
            "biomedical": [
                {"corpus_id": "1", "doc_id": "bio_doc_b", "image_sha256": "sha_bio_1"},
            ],
            "esg": [
                {"corpus_id": "1", "doc_id": "esg_doc_c", "image_sha256": "sha_esg_1"},
            ],
            "economics": [
                {"corpus_id": "1", "doc_id": "eco_doc_d", "image_sha256": "sha_eco_1"},
            ],
        }
        confirmation_queries = {
            "finance_en": [
                {"query_id": "0", "query": "What was Citigroup operating income in 2024?", "language": "english"},
            ],
            "biomedical": [
                {"query_id": "0", "query": "What protein initiates eukaryotic translation?", "language": "english"},
            ],
            "esg": [
                {"query_id": "0", "query": "How much Scope 3 emission was reported?", "language": "english"},
            ],
            "economics": [
                {"query_id": "0", "query": "What was headline CPI inflation in 2023?", "language": "english"},
            ],
        }

        audit, manifest = run_overlap_audit(confirmation_corpora, confirmation_queries, {})
        for slug in CONFIRMATION_SPECS:
            self.assertEqual(audit["excluded_doc_ids"][slug], [])
            self.assertEqual(audit["excluded_page_ids"][slug], [])
            self.assertEqual(audit["excluded_query_ids"][slug], [])
            self.assertEqual(manifest["subsets"][slug]["locked_page_count"], 1)
            self.assertEqual(manifest["subsets"][slug]["locked_query_count"], 1)

        fin_q = manifest["subsets"]["finance_en"]["queries"][0]
        bio_q = manifest["subsets"]["biomedical"]["queries"][0]
        self.assertEqual(fin_q["query_id"], "0")
        self.assertEqual(bio_q["query_id"], "0")
        self.assertEqual(fin_q["namespaced_query_id"], "finance_en::0")
        self.assertEqual(bio_q["namespaced_query_id"], "biomedical::0")
        self.assertEqual(
            len(
                {
                    manifest["subsets"][slug]["queries"][0]["namespaced_query_id"]
                    for slug in CONFIRMATION_SPECS
                }
            ),
            4,
        )
        self.assertEqual(manifest["total_locked_queries"], 4)

    def test_hf_url_guard_rejects_qrels_and_docs_paths(self) -> None:
        self.assertEqual(
            assert_label_free_hf_path("queries/test-00000-of-00001.parquet"),
            "queries/test-00000-of-00001.parquet",
        )
        self.assertIn(
            "/queries/test-00000-of-00001.parquet",
            build_hf_resolve_url(
                "vidore/vidore_v3_finance_en",
                "7f432c176d82e27546501ad8064a713ac3071809",
                "queries/test-00000-of-00001.parquet",
            ),
        )
        self.assertIn(
            "/tree/",
            build_hf_tree_url(
                "vidore/biomedical_lectures_eng_v2",
                "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
                "corpus",
            ),
        )

        for forbidden in (
            "qrels/test-00000-of-00001.parquet",
            "QRELS/train.parquet",
            "https://huggingface.co/datasets/vidore/vidore_v3_finance_en/resolve/main/qrels/test-00000-of-00001.parquet",
            "docs/test-00000-of-00001.parquet",
        ):
            with self.assertRaises(ValueError):
                assert_label_free_hf_path(forbidden)

        with self.assertRaises(ValueError):
            build_hf_tree_url(
                "vidore/vidore_v3_finance_en",
                "7f432c176d82e27546501ad8064a713ac3071809",
                "qrels",
            )
        with self.assertRaises(ValueError):
            build_hf_resolve_url(
                "vidore/vidore_v3_finance_en",
                "7f432c176d82e27546501ad8064a713ac3071809",
                "qrels/test-00000-of-00001.parquet",
            )

    def test_load_prior_references_offline_and_rejects_forbidden_audit_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_root = tmp / "data_root"
            repo_root = tmp / "repo_root"
            prior_cache_root = tmp / "prior_cache"

            vidoseek_json = data_root / "data" / "raw" / "vidoseek-e91a92b" / "vidoseek.json"
            vidoseek_json.parent.mkdir(parents=True, exist_ok=True)
            vidoseek_json.write_text(
                json.dumps(
                    {
                        "examples": [
                            {
                                "uid": "doc1_0",
                                "query": "What is the 2024 operating margin?",
                                "meta_info": {"file_name": "doc1.pdf"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            page_hashes_csv = (
                data_root
                / "results"
                / "m2.6"
                / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
                / "output"
                / "page_hashes.csv"
            )
            page_hashes_csv.parent.mkdir(parents=True, exist_ok=True)
            page_hashes_csv.write_text(
                "page_id,document_id,image_sha256\ndoc1_p1,doc1,abc123\n",
                encoding="utf-8",
            )

            hr_dir = prior_cache_root / "vidore_run" / "hr"
            hr_dir.mkdir(parents=True, exist_ok=True)
            (hr_dir / "page_to_doc.json").write_text(
                json.dumps({"0": "hr_doc_1"}), encoding="utf-8"
            )
            (hr_dir / "queries.json").write_text(
                json.dumps({"queries": [["0", "How many employees participated in training?"]]}),
                encoding="utf-8",
            )
            (hr_dir / "dataset_pack.json").write_text(
                json.dumps({"dataset": "vidore/vidore_v3_hr", "query_ids": ["0"]}),
                encoding="utf-8",
            )

            live_cs_json = tmp / "live_cs.json"
            live_cs_json.write_text(
                json.dumps(
                    {
                        "doc_ids": ["cs_textbook_a"],
                        "queries": ["What is the time complexity of binary search?"],
                    }
                ),
                encoding="utf-8",
            )

            refs = load_prior_references(
                data_root=data_root,
                prior_cache_root=prior_cache_root,
                repo_root=repo_root,
                download_dir=tmp / "downloads",
                include_live_cs=True,
                live_cs_queries_json=live_cs_json,
            )
            self.assertTrue(refs["vidoseek"]["available"])
            self.assertTrue(refs["vidoseek"]["image_sha256_checked"])
            self.assertEqual(refs["vidoseek"]["image_sha256s"], ["abc123"])
            self.assertTrue(refs["phase1_vidore"]["available"])
            self.assertEqual(refs["phase1_vidore"]["doc_ids"], ["hr_doc_1"])
            self.assertEqual(
                refs["phase1_vidore"]["queries"],
                ["How many employees participated in training?"],
            )
            self.assertTrue(refs["live_cs"]["available"])
            self.assertFalse(refs["vimdoc"]["available"])

            # Verify Parquet column projection skips forbidden columns on disk.
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_path = tmp / "queries.parquet"
            table = pa.table(
                {
                    "query-id": ["q1", "q2"],
                    "query": ["What is GDP?", "Quelle est la taille ?"],
                    "language": ["english", "french"],
                    "gpt-4o-reasoning": ["forbidden 1", "forbidden 2"],
                    "answer": ["ans1", "ans2"],
                }
            )
            pq.write_table(table, pq_path)
            projected = _read_parquet_allow_listed_rows(
                [pq_path], ("query_id", "query-id", "query", "language")
            )
            sanitized = sanitize_query_rows(projected, version="v2")
            self.assertEqual(
                sanitized,
                [{"query_id": "q1", "query": "What is GDP?", "language": "english"}],
            )
            _assert_no_forbidden_keys(projected)
            _assert_no_forbidden_keys(sanitized)

        # Passing unsanitized forbidden fields directly to run_overlap_audit must be rejected.
        with self.assertRaises(ValueError):
            run_overlap_audit(
                {"finance_en": [{"corpus_id": "p1", "doc_id": "d1", "image_sha256": "h1"}]},
                {
                    "finance_en": [
                        {
                            "query_id": "q1",
                            "query": "Valid?",
                            "language": "english",
                            "raw_answers": ["leak"],
                        }
                    ]
                },
                {},
            )


if __name__ == "__main__":
    unittest.main()
