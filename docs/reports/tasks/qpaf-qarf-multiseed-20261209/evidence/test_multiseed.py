"""TDD test suite for Mục 3 multi-seed QPAF vs QARF vs trained static ablation."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import time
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


from multiseed_engine import (  # noqa: E402
    evaluate_diagnostic,
    lock_policy,
    main as engine_main,
    open_confirmation,
    parse_qrels_allow_list,
    seal_predictions,
)
from multiseed_math import (  # noqa: E402
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    G3_MAGNITUDE_REF,
    MODEL_NAMES,
    SEEDS,
    TIE_TOL,
    TRACK_NAMES,
    build_subset_clusters,
    classify_verdict,
    compute_multiseed_query_metrics,
    compute_wtl,
    evaluate_contrast_pass,
    rank_pages,
    score_query_ranking,
    stratified_cluster_bootstrap,
)


def _make_contrast_eval(
    *,
    passed: bool,
    mean: float = 0.02,
    ci_low: float = 0.005,
    ci_high: float = 0.035,
    status: str | None = None,
    ci_key: str = "ci95",
    finance_k: int = 6,
) -> dict:
    """Construct a valid `evaluate_contrast_pass`-shaped summary for verdict matrix tests."""
    actual_status = status if status is not None else ("PASS" if passed else "NOT_CONFIRMED")
    return {
        "passed": passed,
        "status": actual_status,
        "ci_key": ci_key,
        "mean": mean,
        "ci": [ci_low, ci_high],
        "ci_lower_positive": ci_low > 0.0,
        "per_seed_means": {str(s): mean for s in SEEDS},
        "positive_seed_count": 3 if passed else 0,
        "all_seeds_positive": passed,
        "pass_base_pooled": passed or actual_status == "CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER",
        "meets_g3_0p01_ref": mean >= G3_MAGNITUDE_REF,
        "g3_magnitude_ref": G3_MAGNITUDE_REF,
        "finance_k": finance_k,
        "pooled_ci_conditional_on_single_finance_cluster": finance_k == 1,
        "v2_replication": None,
    }


class TestMultiseedMathAndEngine(unittest.TestCase):
    """Task 2: Multi-seed metric averaging, stratified cluster bootstrap, verdicts, and seal/open."""

    def test_qrels_allow_list_parser_strips_v2_and_v3_aux_fields(self) -> None:
        v2_rows = [
            {
                "query-id": "bio_q1",
                "corpus-id": "bio_p1",
                "score": 1,
                "is-answerable": True,
                "answer": "ATP synthase",
                "summary": "Should be stripped",
                "gpt-4o-reasoning": "Should be stripped",
            },
            {
                "query-id": "bio_q1",
                "corpus-id": "bio_p2",
                "score": 0,
                "is-answerable": False,
                "answer": "",
            },
        ]
        v2_parsed = parse_qrels_allow_list(v2_rows, version="v2")
        self.assertEqual(v2_parsed, {"bio_q1": {"bio_p1": 1.0, "bio_p2": 0.0}})
        self.assertIs(type(v2_parsed["bio_q1"]["bio_p1"]), float)
        _assert_no_forbidden_keys(v2_parsed)

        v3_rows = [
            {
                "query_id": "fin_q1",
                "corpus_id": "fin_p1",
                "score": 2,
                "content_type": "table",
                "bounding_boxes": [[10, 20, 30, 40]],
                "raw_answers": ["$1.2B"],
                "answer": "$1.2B",
            },
            {
                "query_id": "fin_q1",
                "corpus_id": "fin_p2",
                "score": 1,
                "content_type": "text",
                "bounding_boxes": [],
            },
        ]
        v3_parsed = parse_qrels_allow_list(v3_rows, version="v3")
        self.assertEqual(v3_parsed, {"fin_q1": {"fin_p1": 2.0, "fin_p2": 1.0}})
        _assert_no_forbidden_keys(v3_parsed)

        for bad_row in (
            {"query_id": "q1", "corpus_id": "p1", "score": -0.5},
            {"query_id": "q1", "corpus_id": "p1", "score": float("nan")},
            {"query_id": "q1", "corpus_id": "p1", "score": float("inf")},
            {"query_id": "q1", "corpus_id": "p1", "score": True},
            {"query_id": "", "corpus_id": "p1", "score": 1.0},
            {"query_id": "q1", "corpus_id": " ", "score": 1.0},
        ):
            with self.assertRaises(ValueError):
                parse_qrels_allow_list([bad_row], version="v3")

        with self.assertRaises(ValueError):
            parse_qrels_allow_list(v3_rows, version="v1")

    def test_seed_averaged_metric_differs_from_score_averaged_ensemble(self) -> None:
        self.assertEqual(SEEDS, (20260820, 20260821, 20260822))
        self.assertEqual(BOOTSTRAP_DRAWS, 10_000)
        self.assertEqual(BOOTSTRAP_SEED, 20261209)
        self.assertEqual(TIE_TOL, 1e-12)
        self.assertEqual(G3_MAGNITUDE_REF, 0.01)

        # Tie-break & NaN guard check on rank_pages + direct score_query_ranking full-IDCG check.
        self.assertEqual(
            rank_pages({"p_b": 0.5, "p_a": 0.5, "p_c": 0.8}),
            ["p_c", "p_a", "p_b"],
        )
        self.assertAlmostEqual(
            score_query_ranking(["p_kept"], {"p_excluded": 2.0, "p_kept": 1.0}, graded=True)["ndcg10"],
            1.0 / (2.0 + 1.0 / math.log2(3)),
            places=12,
        )
        self.assertEqual(
            score_query_ranking(["p_a"], {}, graded=True),
            {"ndcg10": 0.0, "hit1": 0.0, "hit3": 0.0, "recall1": 0.0, "recall20": 0.0},
        )
        with self.assertRaises(ValueError):
            rank_pages({"p_a": float("nan")})
        with self.assertRaises(ValueError):
            rank_pages({"p_a": float("inf")})

        # For q1 (p_pos relevant), qpaf_sa puts p_pos at rank 2 in EVERY individual seed,
        # yet averaging predicted scores across the 3 seeds elevates p_pos to rank 1!
        # Meanwhile qarf_sa keeps p_pos at rank 2 in both per-seed and ensemble.
        # For q2, qpaf_sa beats qarf_sa on seed-averaged nDCG@10.
        # For q3, qpaf_sa loses to qarf_sa on seed-averaged nDCG@10.
        qrels = {
            "q1": {"p_pos": 1.0},
            "q2": {"p_pos": 1.0},
            "q3": {"p_pos": 1.0},
        }
        locked_qids = ["q1", "q2", "q3"]

        preds = {m: {str(s): {} for s in SEEDS} for m in MODEL_NAMES}
        # Baseline identical scores for trained_static, qarf_v1, qpaf_v1, qarf_sa
        for m in ("trained_static", "qarf_v1", "qpaf_v1", "qarf_sa"):
            for s in SEEDS:
                s_str = str(s)
                preds[m][s_str]["q1"] = {"p_pos": 0.5, "p_neg1": 0.9, "p_neg2": 0.2}
                preds[m][s_str]["q2"] = {"p_pos": 0.1, "p_neg1": 0.9, "p_neg2": 0.5}
                preds[m][s_str]["q3"] = {"p_pos": 0.9, "p_neg1": 0.4, "p_neg2": 0.2}

        # qpaf_sa on q1: rank 2 in all 3 seeds, rank 1 in score-averaged ensemble (0.60 > 0.50 > 0.30).
        preds["qpaf_sa"][str(SEEDS[0])]["q1"] = {"p_pos": 0.60, "p_neg1": 0.70, "p_neg2": 0.10}
        preds["qpaf_sa"][str(SEEDS[1])]["q1"] = {"p_pos": 0.60, "p_neg1": 0.10, "p_neg2": 0.70}
        preds["qpaf_sa"][str(SEEDS[2])]["q1"] = {"p_pos": 0.60, "p_neg1": 0.70, "p_neg2": 0.10}
        # On q2: wins on 2 seeds (rank 1 vs 3), ties on 1 seed -> positive delta_bar(q2).
        preds["qpaf_sa"][str(SEEDS[0])]["q2"] = {"p_pos": 0.95, "p_neg1": 0.2, "p_neg2": 0.1}
        preds["qpaf_sa"][str(SEEDS[1])]["q2"] = {"p_pos": 0.95, "p_neg1": 0.2, "p_neg2": 0.1}
        preds["qpaf_sa"][str(SEEDS[2])]["q2"] = {"p_pos": 0.10, "p_neg1": 0.9, "p_neg2": 0.5}
        # On q3: loses on all 3 seeds -> negative delta_bar(q3).
        for s in SEEDS:
            preds["qpaf_sa"][str(s)]["q3"] = {"p_pos": 0.1, "p_neg1": 0.9, "p_neg2": 0.5}

        metrics_out = compute_multiseed_query_metrics(preds, qrels, locked_qids, graded=False)
        rank2_ndcg = 1.0 / math.log2(3)

        # Verify per-seed and seed-averaged metrics for qpaf_sa on q1.
        for s in SEEDS:
            self.assertAlmostEqual(
                metrics_out["per_seed"]["qpaf_sa"][str(s)]["q1"]["ndcg10"],
                rank2_ndcg,
                places=12,
            )
            self.assertEqual(metrics_out["per_seed"]["qpaf_sa"][str(s)]["q1"]["hit1"], 0.0)
        self.assertAlmostEqual(
            metrics_out["seed_averaged_per_query"]["qpaf_sa"]["q1"]["ndcg10"],
            rank2_ndcg,
            places=12,
        )
        self.assertEqual(metrics_out["seed_averaged_per_query"]["qpaf_sa"]["q1"]["hit1"], 0.0)

        # Ensemble score-averaged MUST differ on q1 and live strictly in its own block.
        self.assertAlmostEqual(
            metrics_out["ensemble_score_averaged"]["qpaf_sa"]["q1"]["ndcg10"],
            1.0,
            places=12,
        )
        self.assertEqual(metrics_out["ensemble_score_averaged"]["qpaf_sa"]["q1"]["hit1"], 1.0)
        self.assertAlmostEqual(
            metrics_out["ensemble_score_averaged"]["qarf_sa"]["q1"]["ndcg10"],
            rank2_ndcg,
            places=12,
        )

        # W/T/L on seed-averaged delta_bar(q): q1 is TIE (0.0), q2 is WIN, q3 is LOSS!
        deltas_bar = {
            qid: (
                metrics_out["seed_averaged_per_query"]["qpaf_sa"][qid]["ndcg10"]
                - metrics_out["seed_averaged_per_query"]["qarf_sa"][qid]["ndcg10"]
            )
            for qid in locked_qids
        }
        self.assertAlmostEqual(deltas_bar["q1"], 0.0, places=12)
        self.assertEqual(
            compute_wtl(deltas_bar, locked_qids, tie_tol=TIE_TOL),
            {"win": 1, "tie": 1, "loss": 1},
        )
        # Explicit tie tolerance boundary check (<= 1e-12 tie, > 1e-12 win).
        self.assertEqual(
            compute_wtl({"a": 5e-13, "b": 2e-12, "c": -1e-12, "d": -2e-12}, ["a", "b", "c", "d"]),
            {"win": 1, "tie": 2, "loss": 1},
        )

    def test_open_preserves_locked_denominator_and_full_idcg_on_excluded_pages_and_zero_positives(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audit_path = tmp / "confirmation-overlap-audit.json"
            manifest_path = tmp / "confirmation-queries-manifest.json"
            stage1_path = tmp / "stage1-summary.json"
            train_path = tmp / "training-grid-summary.json"
            policy_path = tmp / "frozen-policy.json"
            raw_pred_path = tmp / "predictions_raw.json"
            sealed_pred_path = tmp / "predictions_sealed.json"
            seal_path = tmp / "confirmation-predictions.seal.json"
            out_path = tmp / "confirmation-results.json"

            # Two subsets: finance_en (2 clean queries across 2 docs) and esg (3 locked queries:
            # q1 normal, q2 affected by excluded doc_dup containing p_dup, q3 zero positives).
            audit_payload = {
                "schema_version": "1.0",
                "qrels_read": False,
                "excluded_doc_ids": {"finance_en": [], "esg": ["doc_dup"]},
                "excluded_page_ids": {"finance_en": [], "esg": ["p_dup"]},
                "excluded_query_ids": {"finance_en": [], "esg": []},
            }
            manifest_payload = {
                "schema_version": "1.0",
                "qrels_read": False,
                "subsets": {
                    "finance_en": {
                        "version": "v3",
                        "locked_query_count": 2,
                        "excluded_doc_ids": [],
                        "excluded_page_ids": [],
                        "queries": [
                            {"query_id": "fq1", "namespaced_query_id": "finance_en::fq1", "query": "Q1", "language": "english"},
                            {"query_id": "fq2", "namespaced_query_id": "finance_en::fq2", "query": "Q2", "language": "english"},
                        ],
                    },
                    "esg": {
                        "version": "v2",
                        "locked_query_count": 3,
                        "excluded_doc_ids": ["doc_dup"],
                        "excluded_page_ids": ["p_dup"],
                        "queries": [
                            {"query_id": "q1", "namespaced_query_id": "esg::q1", "query": "ESG 1", "language": "english"},
                            {"query_id": "q2", "namespaced_query_id": "esg::q2", "query": "ESG 2", "language": "english"},
                            {"query_id": "q3", "namespaced_query_id": "esg::q3", "query": "ESG 3", "language": "english"},
                        ],
                    },
                },
                "total_locked_queries": 5,
            }
            stage1_payload = {
                "schema_version": "1.0",
                "qrels_read": False,
                "subsets": {
                    "finance_en": {"query_count": 2},
                    "esg": {"query_count": 3},
                },
            }
            train_payload = {
                "schema_version": "1.0",
                "qrels_confirmation_read": False,
                "trained_static": {"anchor": [0.1, 0.2, 0.7]},
                "tracks": {
                    "tuned": {
                        "qarf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qarf_sa": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_sa": {"lr": 0.01, "weight_decay": 0.0},
                    },
                    "shared_recipe": {
                        "qarf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qarf_sa": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_sa": {"lr": 0.01, "weight_decay": 0.0},
                    },
                },
            }

            audit_path.write_text(json.dumps(audit_payload), encoding="utf-8")
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
            stage1_path.write_text(json.dumps(stage1_payload), encoding="utf-8")
            train_path.write_text(json.dumps(train_payload), encoding="utf-8")

            lock_policy(train_path, audit_path, manifest_path, stage1_path, policy_path)

            # Build predictions where p_dup is ABSENT (only kept pages appear).
            fin_scores = {
                m: {
                    str(s): {
                        "fq1": {"fp1": 0.9, "fp2": 0.1},
                        "fq2": {"fp2": 0.9, "fp1": 0.1},
                    }
                    for s in SEEDS
                }
                for m in MODEL_NAMES
            }
            esg_scores = {
                m: {
                    str(s): {
                        "q1": {"p1_good": 0.95, "p_other": 0.1},
                        "q2": {"p2_kept": 0.95, "p_other": 0.1},  # p_dup excluded!
                        "q3": {"p3_neg": 0.95, "p_other": 0.1},
                    }
                    for s in SEEDS
                }
                for m in MODEL_NAMES
            }
            predictions = {
                "tuned": {"finance_en": fin_scores, "esg": esg_scores},
                "shared_recipe": {"finance_en": fin_scores, "esg": esg_scores},
            }
            raw_pred_path.write_text(json.dumps(predictions), encoding="utf-8")

            seal_predictions(raw_pred_path, policy_path, manifest_path, sealed_pred_path, seal_path)
            time.sleep(0.02)

            qrels_by_subset = {
                "finance_en": {"fq1": {"fp1": 1.0}, "fq2": {"fp2": 1.0}},
                "esg": {
                    "q1": {"p1_good": 2.0},
                    "q2": {"p_dup": 2.0, "p2_kept": 1.0},
                    "q3": {"p3_neg": 0.0},
                },
            }
            page_to_doc_by_subset = {
                "finance_en": {"fp1": "fin_doc_1", "fp2": "fin_doc_2"},
                "esg": {
                    "p1_good": "doc_clean_1",
                    "p_dup": "doc_dup",
                    "p2_kept": "doc_clean_2",
                    "p3_neg": "doc_clean_3",
                    "p_other": "doc_clean_4",
                },
            }

            result = open_confirmation(
                sealed_pred_path,
                seal_path,
                policy_path,
                manifest_path,
                audit_path,
                qrels_by_subset,
                page_to_doc_by_subset,
                out_path,
                draws=200,
                seed=BOOTSTRAP_SEED,
            )

            self.assertEqual(result["locked_queries_by_subset"]["esg"], 3)
            self.assertEqual(result["total_locked_queries"], 5)
            self.assertEqual(result["queries_affected_by_doc_exclusion"]["esg"], ["q2"])
            self.assertEqual(result["queries_without_positive"]["esg"], ["q3"])

            esg_track = result["tracks"]["tuned"]["per_subset"]["esg"]
            self.assertEqual(esg_track["locked_queries"], 3)
            expected_q2_ndcg = 1.0 / (2.0 + 1.0 / math.log2(3))
            for m in MODEL_NAMES:
                q_metrics = esg_track["seed_averaged_per_query"][m]
                self.assertAlmostEqual(q_metrics["q1"]["ndcg10"], 1.0, places=12)
                # q2 MUST NOT be inflated to 1.0 (full original IDCG preserves p_dup).
                self.assertAlmostEqual(q_metrics["q2"]["ndcg10"], expected_q2_ndcg, places=12)
                self.assertLess(q_metrics["q2"]["ndcg10"], 1.0)
                # q3 with zero positives MUST return 0.0 across all metrics & models.
                for metric_name in ("ndcg10", "hit1", "hit3", "recall1", "recall20"):
                    self.assertEqual(q_metrics["q3"][metric_name], 0.0)

                expected_esg_mean = (1.0 + expected_q2_ndcg + 0.0) / 3.0
                self.assertAlmostEqual(
                    esg_track["seed_averaged_means"][m]["ndcg10"],
                    expected_esg_mean,
                    places=12,
                )

            # Sensitivity block must exist and evaluate strictly ["q1"] on esg.
            sens = result["answerable_unaffected_queries"]
            self.assertIsNotNone(sens)
            self.assertEqual(sens["evaluated_query_ids_by_subset"]["esg"], ["q1"])
            self.assertEqual(sens["query_counts_by_subset"]["esg"], 1)
            self.assertAlmostEqual(
                sens["tracks"]["tuned"]["per_subset"]["esg"]["seed_averaged_means"]["qpaf_sa"]["ndcg10"],
                1.0,
                places=12,
            )

    def test_stratified_cluster_bootstrap_preserves_weights_and_handles_k1_finance(self) -> None:
        # finance_en: 30 queries linked via a shared positive document => K = 1 cluster.
        fin_qids = [f"fq_{i:02d}" for i in range(30)]
        fin_qrels = {qid: {"p_fin_shared": 1.0} for qid in fin_qids}
        fin_p2d = {"p_fin_shared": "fin_doc_singleton"}
        fin_clusters = build_subset_clusters(fin_qids, fin_qrels, fin_p2d)
        self.assertEqual(fin_clusters["cluster_count"], 1)

        # 3 V2 subsets: 10 queries each across 5 docs (2 queries per doc => K = 5 clusters).
        v2_slugs = ("biomedical", "esg", "economics")
        clusters_by_subset = {"finance_en": fin_clusters["clusters"]}
        locked_counts = {"finance_en": 30}
        deltas_zero_v2 = {"finance_en": {q: 0.05 for q in fin_qids}}

        v2_cluster_offsets = [-0.02, 0.02, -0.02, 0.02, 0.0]
        for slug in v2_slugs:
            qids = [f"{slug}_q_{i:02d}" for i in range(10)]
            qrels = {q: {f"{slug}_p_{i // 2}": 1.0} for i, q in enumerate(qids)}
            p2d = {f"{slug}_p_{c}": f"{slug}_doc_{c}" for c in range(5)}
            cinfo = build_subset_clusters(qids, qrels, p2d)
            self.assertEqual(cinfo["cluster_count"], 5)
            clusters_by_subset[slug] = cinfo["clusters"]
            locked_counts[slug] = 10
            deltas_zero_v2[slug] = {q: v2_cluster_offsets[i // 2] for i, q in enumerate(qids)}

        t0 = time.perf_counter()
        boot_all = stratified_cluster_bootstrap(
            deltas_zero_v2,
            clusters_by_subset,
            locked_counts,
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.5)

        self.assertEqual(boot_all["single_cluster_subsets"], ["finance_en"])
        self.assertTrue(boot_all["pooled_ci_conditional_on_single_finance_cluster"])
        fin_summary = boot_all["by_subset"]["finance_en"]
        self.assertAlmostEqual(fin_summary["mean"], 0.05, places=12)
        self.assertAlmostEqual(fin_summary["ci95"][0], 0.05, places=12)
        self.assertAlmostEqual(fin_summary["ci95"][1], 0.05, places=12)
        self.assertEqual(fin_summary["bootstrap_var"], 0.0)
        self.assertEqual(boot_all["pooled"]["finance_en_variance_contribution"], 0.0)

        # Locked weights: 30/60 = 0.5 for finance_en, 10/60 = 1/6 for each V2 subset.
        self.assertAlmostEqual(boot_all["weights"]["finance_en"], 0.5, places=12)
        for slug in v2_slugs:
            self.assertAlmostEqual(boot_all["weights"][slug], 1.0 / 6.0, places=12)
        self.assertAlmostEqual(boot_all["pooled"]["mean"], 0.025, places=12)
        self.assertAlmostEqual(boot_all["macro_equal"]["mean"], 0.0125, places=12)
        self.assertGreater(boot_all["pooled"]["ci95"][0], 0.0)

        # V2-pooled fails because V2 mean is 0.00 -> CI crosses 0.
        v2_boot_fail = stratified_cluster_bootstrap(
            {s: deltas_zero_v2[s] for s in v2_slugs},
            {s: clusters_by_subset[s] for s in v2_slugs},
            {s: locked_counts[s] for s in v2_slugs},
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED,
        )
        self.assertLessEqual(v2_boot_fail["pooled"]["ci95"][0], 0.0)

        eval_conditional = evaluate_contrast_pass(
            boot_all["pooled"],
            {str(s): 0.025 for s in SEEDS},
            v2_pooled_summary=v2_boot_fail["pooled"],
            v2_per_seed_means={str(s): 0.0 for s in SEEDS},
            finance_k=1,
        )
        self.assertFalse(eval_conditional["passed"])
        self.assertEqual(eval_conditional["status"], "CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER")
        self.assertTrue(eval_conditional["pooled_ci_conditional_on_single_finance_cluster"])

        # Now flip V2 deltas to strictly positive across clusters => PASS!
        v2_pos_offsets = [0.04, 0.05, 0.06, 0.05, 0.05]
        deltas_pos_v2 = {
            **deltas_zero_v2,
            **{
                slug: {f"{slug}_q_{i:02d}": v2_pos_offsets[i // 2] for i in range(10)}
                for slug in v2_slugs
            },
        }
        boot_all_pos = stratified_cluster_bootstrap(
            deltas_pos_v2,
            clusters_by_subset,
            locked_counts,
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED,
        )
        v2_boot_pass = stratified_cluster_bootstrap(
            {s: deltas_pos_v2[s] for s in v2_slugs},
            {s: clusters_by_subset[s] for s in v2_slugs},
            {s: locked_counts[s] for s in v2_slugs},
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED,
        )
        self.assertGreater(v2_boot_pass["pooled"]["ci95"][0], 0.0)

        eval_pass = evaluate_contrast_pass(
            boot_all_pos["pooled"],
            {str(s): 0.05 for s in SEEDS},
            v2_pooled_summary=v2_boot_pass["pooled"],
            v2_per_seed_means={str(s): 0.05 for s in SEEDS},
            finance_k=1,
        )
        self.assertTrue(eval_pass["passed"])
        self.assertEqual(eval_pass["status"], "PASS")

    def test_verdict_matrix_covers_all_axes_reconciliation_and_bonferroni(self) -> None:
        p_ok = _make_contrast_eval(passed=True, mean=0.015, ci_low=0.005, ci_high=0.025)
        p_small = _make_contrast_eval(passed=True, mean=0.009, ci_low=0.002, ci_high=0.016)
        p_fail = _make_contrast_eval(passed=False, mean=0.004, ci_low=-0.002, ci_high=0.010)
        p_bonf_fail = _make_contrast_eval(
            passed=False, mean=0.009, ci_low=-0.0005, ci_high=0.0185, ci_key="ci975"
        )
        p_bonf_pass = _make_contrast_eval(
            passed=True, mean=0.015, ci_low=0.002, ci_high=0.028, ci_key="ci975"
        )

        self.assertTrue(p_ok["meets_g3_0p01_ref"])
        self.assertFalse(p_small["meets_g3_0p01_ref"])

        # Case 1: BOTH_V1_AND_SA + DEPLOYABLE_SA_STAGE1_CONFIRMED in both => CONCORDANT.
        v_concordant = classify_verdict(
            {
                "tuned": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_ok,
                        "qpaf_sa - qarf_sa": p_ok,
                        "qpaf_sa - trained_static": p_ok,
                        "qpaf_v1 - trained_static": p_small,
                    },
                    "bonferroni_static": {
                        "qpaf_sa - trained_static": p_bonf_pass,
                        "qpaf_v1 - trained_static": p_bonf_fail,
                    },
                },
                "shared_recipe": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_ok,
                        "qpaf_sa - qarf_sa": p_ok,
                        "qpaf_sa - trained_static": p_ok,
                        "qpaf_v1 - trained_static": p_small,
                    },
                    "bonferroni_static": {
                        "qpaf_sa - trained_static": p_bonf_pass,
                        "qpaf_v1 - trained_static": p_bonf_fail,
                    },
                },
            }
        )
        self.assertEqual(v_concordant["axis1"]["tuned"]["classification"], "BOTH_V1_AND_SA")
        self.assertEqual(v_concordant["axis1"]["shared_recipe"]["classification"], "BOTH_V1_AND_SA")
        self.assertEqual(v_concordant["axis1"]["reconciliation"]["token"], "CONCORDANT")
        self.assertEqual(
            v_concordant["axis2"]["tuned"]["classification"],
            "DEPLOYABLE_SA_STAGE1_CONFIRMED",
        )
        self.assertEqual(v_concordant["axis2"]["reconciliation"]["token"], "CONCORDANT")
        self.assertEqual(v_concordant["axis2"]["scope"], "stage1_ndcg10_qwen_off")
        self.assertTrue(
            v_concordant["bonferroni_static_secondary"]["tuned"]["qpaf_sa - trained_static"]["passed"]
        )
        self.assertFalse(
            v_concordant["bonferroni_static_secondary"]["tuned"]["qpaf_v1 - trained_static"]["passed"]
        )

        # Case 2: Tuned=SA_ONLY, Shared=V1_ONLY => SPLIT_FORMULATION on Axis 1;
        # Tuned=CONFIRMED, Shared=OPEN => PASS_IN_TUNED_UNCONFIRMED_IN_SHARED on Axis 2
        # (even though QPAF-v1 - static passes in Shared, Axis 2 stays OPEN!).
        v_split = classify_verdict(
            {
                "tuned": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_fail,
                        "qpaf_sa - qarf_sa": p_ok,
                        "qpaf_sa - trained_static": p_ok,
                        "qpaf_v1 - trained_static": p_fail,
                    },
                    "bonferroni_static": {
                        "qpaf_sa - trained_static": p_bonf_pass,
                        "qpaf_v1 - trained_static": p_bonf_fail,
                    },
                },
                "shared_recipe": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_ok,
                        "qpaf_sa - qarf_sa": p_fail,
                        "qpaf_sa - trained_static": p_fail,
                        "qpaf_v1 - trained_static": p_ok,
                    },
                    "bonferroni_static": {
                        "qpaf_sa - trained_static": p_bonf_fail,
                        "qpaf_v1 - trained_static": p_bonf_pass,
                    },
                },
            }
        )
        self.assertEqual(v_split["axis1"]["tuned"]["classification"], "SA_ONLY")
        self.assertEqual(v_split["axis1"]["shared_recipe"]["classification"], "V1_ONLY")
        self.assertEqual(v_split["axis1"]["reconciliation"]["token"], "SPLIT_FORMULATION")
        self.assertEqual(v_split["axis1"]["reconciliation"]["confirmed_intersection"], [])
        self.assertTrue(
            v_split["axis1"]["reconciliation"]["requires_direct_did_ci_for_cross_track_claim"]
        )
        self.assertEqual(
            v_split["axis2"]["tuned"]["classification"],
            "DEPLOYABLE_SA_STAGE1_CONFIRMED",
        )
        self.assertEqual(
            v_split["axis2"]["shared_recipe"]["classification"],
            "DEPLOYABLE_STAGE1_OPEN",
        )
        self.assertEqual(
            v_split["axis2"]["reconciliation"]["token"],
            "PASS_IN_TUNED_UNCONFIRMED_IN_SHARED",
        )

        # Case 3: Tuned=NEITHER + OPEN, Shared=SA_ONLY + CONFIRMED => PASS_IN_SHARED_UNCONFIRMED_IN_TUNED.
        v_shared_only = classify_verdict(
            {
                "tuned": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_fail,
                        "qpaf_sa - qarf_sa": p_fail,
                        "qpaf_sa - trained_static": p_fail,
                        "qpaf_v1 - trained_static": p_fail,
                    }
                },
                "shared_recipe": {
                    "contrasts": {
                        "qpaf_v1 - qarf_v1": p_fail,
                        "qpaf_sa - qarf_sa": p_ok,
                        "qpaf_sa - trained_static": p_ok,
                        "qpaf_v1 - trained_static": p_fail,
                    }
                },
            }
        )
        self.assertEqual(v_shared_only["axis1"]["tuned"]["classification"], "NEITHER")
        self.assertEqual(v_shared_only["axis1"]["shared_recipe"]["classification"], "SA_ONLY")
        self.assertEqual(
            v_shared_only["axis1"]["reconciliation"]["token"],
            "PASS_IN_SHARED_UNCONFIRMED_IN_TUNED",
        )
        self.assertEqual(
            v_shared_only["axis2"]["reconciliation"]["token"],
            "PASS_IN_SHARED_UNCONFIRMED_IN_TUNED",
        )

    def test_seal_and_open_reject_tamper_overwrite_and_bad_utc(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audit_path = tmp / "confirmation-overlap-audit.json"
            manifest_path = tmp / "confirmation-queries-manifest.json"
            stage1_path = tmp / "stage1-summary.json"
            train_path = tmp / "training-grid-summary.json"
            policy_path = tmp / "frozen-policy.json"
            raw_pred_path = tmp / "predictions_raw.json"
            sealed_pred_path = tmp / "predictions_sealed.json"
            seal_path = tmp / "confirmation-predictions.seal.json"
            out_path = tmp / "confirmation-results.json"

            audit_payload = {
                "schema_version": "1.0",
                "qrels_read": False,
                "excluded_doc_ids": {"finance_en": [], "biomedical": [], "esg": [], "economics": []},
                "excluded_page_ids": {"finance_en": [], "biomedical": [], "esg": [], "economics": []},
                "excluded_query_ids": {"finance_en": [], "biomedical": [], "esg": [], "economics": []},
            }
            subsets = ("finance_en", "biomedical", "esg", "economics")
            manifest_subsets = {}
            stage1_subsets = {}
            qrels_by_subset = {}
            page_to_doc_by_subset = {}
            track_preds = {t: {} for t in TRACK_NAMES}

            for slug in subsets:
                version = "v3" if slug == "finance_en" else "v2"
                qids = [f"{slug}_q1", f"{slug}_q2"]
                manifest_subsets[slug] = {
                    "version": version,
                    "locked_query_count": 2,
                    "excluded_doc_ids": [],
                    "excluded_page_ids": [],
                    "queries": [
                        {
                            "query_id": qid,
                            "namespaced_query_id": f"{slug}::{qid}",
                            "query": f"Query {qid}",
                            "language": "english",
                        }
                        for qid in qids
                    ],
                }
                stage1_subsets[slug] = {"query_count": 2}
                qrels_by_subset[slug] = {
                    qids[0]: {f"{slug}_p1": 1.0},
                    qids[1]: {f"{slug}_p2": 1.0},
                }
                page_to_doc_by_subset[slug] = {
                    f"{slug}_p1": f"{slug}_d1",
                    f"{slug}_p2": f"{slug}_d2",
                }
                for track in TRACK_NAMES:
                    track_preds[track][slug] = {}
                    for model in MODEL_NAMES:
                        track_preds[track][slug][model] = {}
                        is_qpaf = model.startswith("qpaf")
                        for seed in SEEDS:
                            track_preds[track][slug][model][str(seed)] = {
                                qids[0]: {
                                    f"{slug}_p1": 0.9 if is_qpaf else 0.4,
                                    f"{slug}_p2": 0.2 if is_qpaf else 0.8,
                                },
                                qids[1]: {
                                    f"{slug}_p2": 0.9 if is_qpaf else 0.4,
                                    f"{slug}_p1": 0.2 if is_qpaf else 0.8,
                                },
                            }

            manifest_payload = {
                "schema_version": "1.0",
                "qrels_read": False,
                "subsets": manifest_subsets,
                "total_locked_queries": 8,
            }
            stage1_payload = {"schema_version": "1.0", "qrels_read": False, "subsets": stage1_subsets}
            train_payload = {
                "schema_version": "1.0",
                "qrels_confirmation_read": False,
                "trained_static": {"anchor": [0.0, 0.1, 0.9]},
                "tracks": {
                    t: {
                        "qarf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_v1": {"lr": 0.01, "weight_decay": 0.0},
                        "qarf_sa": {"lr": 0.01, "weight_decay": 0.0},
                        "qpaf_sa": {"lr": 0.01, "weight_decay": 0.0},
                    }
                    for t in TRACK_NAMES
                },
            }

            audit_path.write_text(json.dumps(audit_payload), encoding="utf-8")
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
            stage1_path.write_text(json.dumps(stage1_payload), encoding="utf-8")
            train_path.write_text(json.dumps(train_payload), encoding="utf-8")

            policy = lock_policy(train_path, audit_path, manifest_path, stage1_path, policy_path)
            self.assertFalse(policy["qrels_confirmation_read"])
            _assert_no_forbidden_keys(policy)

            # Sealing predictions containing qrels or forbidden fields must be refused.
            bad_pred_path = tmp / "bad_preds.json"
            bad_pred_path.write_text(
                json.dumps({"tracks": track_preds, "qrels": qrels_by_subset}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                seal_predictions(
                    bad_pred_path,
                    policy_path,
                    manifest_path,
                    tmp / "never_pred.json",
                    tmp / "never_seal.json",
                )

            raw_pred_path.write_text(json.dumps({"tracks": track_preds}), encoding="utf-8")
            seal = seal_predictions(
                raw_pred_path, policy_path, manifest_path, sealed_pred_path, seal_path
            )
            self.assertFalse(seal["qrels_read"])
            self.assertEqual(
                seal["subset_locked_counts"],
                {"finance_en": 2, "biomedical": 2, "esg": 2, "economics": 2},
            )

            # Re-sealing to existing files must refuse overwrite.
            with self.assertRaises(FileExistsError):
                seal_predictions(
                    raw_pred_path, policy_path, manifest_path, sealed_pred_path, seal_path
                )

            # 1-byte mutation to sealed predictions must fail SHA-256 verification.
            tampered_pred = tmp / "tampered_pred.json"
            pred_bytes = sealed_pred_path.read_bytes()
            idx = pred_bytes.rfind(b"0.9")
            self.assertNotEqual(idx, -1)
            tampered_pred.write_bytes(pred_bytes[:idx] + b"0.8" + pred_bytes[idx + 3 :])
            with self.assertRaises(ValueError):
                open_confirmation(
                    tampered_pred,
                    seal_path,
                    policy_path,
                    manifest_path,
                    audit_path,
                    qrels_by_subset,
                    page_to_doc_by_subset,
                    tmp / "out_tamper_pred.json",
                    draws=100,
                )

            # 1-byte mutation to policy must fail SHA-256 verification.
            tampered_policy = tmp / "tampered_policy.json"
            pol_bytes = policy_path.read_bytes()
            tampered_policy.write_bytes(pol_bytes.replace(b"0.9", b"0.8", 1))
            with self.assertRaises(ValueError):
                open_confirmation(
                    sealed_pred_path,
                    seal_path,
                    tampered_policy,
                    manifest_path,
                    audit_path,
                    qrels_by_subset,
                    page_to_doc_by_subset,
                    tmp / "out_tamper_policy.json",
                    draws=100,
                )

            # Future sealed_utc (sealed_utc >= opened_utc) must be rejected.
            bad_utc_seal = tmp / "bad_utc.seal.json"
            bad_seal_data = dict(seal)
            bad_seal_data["sealed_utc"] = "2099-01-01T00:00:00+00:00"
            bad_utc_seal.write_text(json.dumps(bad_seal_data), encoding="utf-8")
            with self.assertRaises(ValueError):
                open_confirmation(
                    sealed_pred_path,
                    bad_utc_seal,
                    policy_path,
                    manifest_path,
                    audit_path,
                    qrels_by_subset,
                    page_to_doc_by_subset,
                    tmp / "out_bad_utc.json",
                    draws=100,
                )

            time.sleep(0.02)
            # Valid open succeeds and writes create-once output.
            result = open_confirmation(
                sealed_pred_path,
                seal_path,
                policy_path,
                manifest_path,
                audit_path,
                qrels_by_subset,
                page_to_doc_by_subset,
                out_path,
                draws=200,
            )
            self.assertLess(result["sealed_utc"], result["opened_utc"])
            _assert_no_forbidden_keys(result)
            json.loads(out_path.read_text(encoding="utf-8"))

            # Re-running open onto existing output must raise FileExistsError.
            with self.assertRaises(FileExistsError):
                open_confirmation(
                    sealed_pred_path,
                    seal_path,
                    policy_path,
                    manifest_path,
                    audit_path,
                    qrels_by_subset,
                    page_to_doc_by_subset,
                    out_path,
                    draws=200,
                )

            # Verify CLI open with HF-style qrels parquet shards containing forbidden columns,
            # plus eval-diagnostic smoke test.
            qrels_dir = tmp / "qrels_dl"
            p2d_dir = tmp / "p2d"
            for slug in subsets:
                (qrels_dir / slug).mkdir(parents=True, exist_ok=True)
                (p2d_dir / slug).mkdir(parents=True, exist_ok=True)
                (p2d_dir / slug / "page_to_doc.json").write_text(
                    json.dumps(page_to_doc_by_subset[slug]), encoding="utf-8"
                )
                qids_list = [f"{slug}_q1", f"{slug}_q2"]
                pids_list = [f"{slug}_p1", f"{slug}_p2"]
                if slug == "finance_en":
                    tbl = pa.table(
                        {
                            "query_id": qids_list,
                            "corpus_id": pids_list,
                            "score": [1, 1],
                            "content_type": ["table", "text"],
                            "bounding_boxes": [[], []],
                        }
                    )
                else:
                    tbl = pa.table(
                        {
                            "query-id": qids_list,
                            "corpus-id": pids_list,
                            "score": [1, 1],
                            "is-answerable": [True, True],
                            "answer": ["a1", "a2"],
                        }
                    )
                pq.write_table(tbl, qrels_dir / slug / "test-00000-of-00001.parquet")

            cli_out = tmp / "cli_confirmation_results.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = engine_main(
                    [
                        "open",
                        "--sealed-predictions",
                        str(sealed_pred_path),
                        "--seal",
                        str(seal_path),
                        "--policy",
                        str(policy_path),
                        "--manifest",
                        str(manifest_path),
                        "--audit",
                        str(audit_path),
                        "--qrels-dir",
                        str(qrels_dir),
                        "--page-to-doc-dir",
                        str(p2d_dir),
                        "--draws",
                        "100",
                        "--out",
                        str(cli_out),
                    ]
                )
            self.assertEqual(rc, 0)
            cli_payload = json.loads(cli_out.read_text(encoding="utf-8"))
            _assert_no_forbidden_keys(cli_payload)
            self.assertEqual(cli_payload["verdict"]["axis1"]["tuned"]["classification"], "BOTH_V1_AND_SA")
            self.assertEqual(
                cli_payload["verdict"]["axis2"]["tuned"]["classification"],
                "DEPLOYABLE_SA_STAGE1_CONFIRMED",
            )

            diag_preds = {
                "tuned": {"vidoseek_test_clean": track_preds["tuned"]["finance_en"]},
                "shared_recipe": {"vidoseek_test_clean": track_preds["shared_recipe"]["finance_en"]},
            }
            diag_preds_path = tmp / "diag_preds.json"
            diag_qrels_path = tmp / "diag_qrels.json"
            diag_p2d_path = tmp / "diag_p2d.json"
            diag_out_path = tmp / "diag_out.json"
            diag_preds_path.write_text(json.dumps(diag_preds), encoding="utf-8")
            diag_qrels_path.write_text(json.dumps(qrels_by_subset["finance_en"]), encoding="utf-8")
            diag_p2d_path.write_text(
                json.dumps(page_to_doc_by_subset["finance_en"]), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                diag_rc = engine_main(
                    [
                        "eval-diagnostic",
                        "--dataset-name",
                        "vidoseek_test_clean",
                        "--predictions",
                        str(diag_preds_path),
                        "--qrels",
                        str(diag_qrels_path),
                        "--page-to-doc",
                        str(diag_p2d_path),
                        "--no-graded",
                        "--draws",
                        "100",
                        "--out",
                        str(diag_out_path),
                    ]
                )
            self.assertEqual(diag_rc, 0)
            diag = json.loads(diag_out_path.read_text(encoding="utf-8"))
            self.assertTrue(diag["diagnostic_only"])
            self.assertFalse(diag["graded"])
            self.assertEqual(diag["total_queries"], 2)

            multi_diag = evaluate_diagnostic(
                {
                    "tuned": {k: track_preds["tuned"][k] for k in ("biomedical", "esg")},
                    "shared_recipe": {k: track_preds["shared_recipe"][k] for k in ("biomedical", "esg")},
                },
                {k: qrels_by_subset[k] for k in ("biomedical", "esg")},
                {k: page_to_doc_by_subset[k] for k in ("biomedical", "esg")},
                graded=True,
                dataset_name="vidore_phase1_diagnostic",
                draws=100,
            )
            self.assertTrue(multi_diag["diagnostic_only"])
            self.assertTrue(multi_diag["graded"])
            self.assertEqual(multi_diag["total_queries"], 4)


def _make_modal_stub(*, is_local: bool):
    """Build a minimal `modal` module stub for offline worker unit tests."""
    import types

    stub = types.ModuleType("modal")
    stub.is_local = lambda: is_local

    class _StubImage:
        def apt_install(self, *_args, **_kwargs):
            return self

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


class TestModalWorkersAndGrid(unittest.TestCase):
    """Task 3: V2 OCR worker, Stage-1 L4 extractor, 72-run CPU trainer/scorer, and /root/ imports."""

    def test_v1_shared_recipe_allows_independent_best_epochs_and_tie_break_order(self) -> None:
        trainer_mod = _import_worker_with_stub("modal_train_eval_cpu", is_local=False)

        self.assertEqual(trainer_mod.SEEDS, (20260820, 20260821, 20260822))
        self.assertEqual(trainer_mod.CANONICAL_CONFIG, (0.01, 0.0))
        self.assertEqual(
            trainer_mod.TUNING_GRID,
            (
                (0.005, 0.0),
                (0.005, 1e-4),
                (0.01, 0.0),
                (0.01, 1e-4),
                (0.02, 0.0),
                (0.02, 1e-4),
            ),
        )

        # 1. Clear winner (> tie_tol above canonical) must win.
        clear_scores = {
            (0.005, 0.0): {20260820: 0.84, 20260821: 0.84, 20260822: 0.84},
            (0.005, 1e-4): {20260820: 0.85, 20260821: 0.85, 20260822: 0.85},
            (0.01, 0.0): {20260820: 0.86, 20260821: 0.86, 20260822: 0.86},
            (0.01, 1e-4): {20260820: 0.861, 20260821: 0.861, 20260822: 0.861},
            (0.02, 0.0): {20260820: 0.855, 20260821: 0.855, 20260822: 0.855},
            (0.02, 1e-4): {20260820: 0.85, 20260821: 0.85, 20260822: 0.85},
        }
        self.assertEqual(trainer_mod.select_best_grid_config(clear_scores), (0.01, 1e-4))

        # 2. Tie within 1e-12 with canonical (0.01, 0.0) prefers canonical even if another is +5e-13 higher.
        canonical_tie = dict(clear_scores)
        canonical_tie[(0.01, 1e-4)] = {20260820: 0.85, 20260821: 0.85, 20260822: 0.85}
        canonical_tie[(0.005, 0.0)] = {
            20260820: 0.86 + 5e-13,
            20260821: 0.86 + 5e-13,
            20260822: 0.86 + 5e-13,
        }
        self.assertEqual(trainer_mod.select_best_grid_config(canonical_tie), (0.01, 0.0))

        # 3. Tie within 1e-12 excluding canonical prefers smaller lr, then smaller weight_decay.
        noncanonical_tie = {
            (0.005, 0.0): {20260820: 0.87 - 4e-13, 20260821: 0.87 - 4e-13, 20260822: 0.87 - 4e-13},
            (0.005, 1e-4): {20260820: 0.87, 20260821: 0.87, 20260822: 0.87},
            (0.01, 0.0): {20260820: 0.85, 20260821: 0.85, 20260822: 0.85},
            (0.01, 1e-4): {20260820: 0.85, 20260821: 0.85, 20260822: 0.85},
            (0.02, 0.0): {20260820: 0.87, 20260821: 0.87, 20260822: 0.87},
            (0.02, 1e-4): {20260820: 0.85, 20260821: 0.85, 20260822: 0.85},
        }
        self.assertEqual(trainer_mod.select_best_grid_config(noncanonical_tie), (0.005, 0.0))

        # 4. Shared-recipe v1 records independent best_epoch per gate & seed and plugs into lock_policy.
        synthetic_runs = []
        for gate in ("qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa"):
            for lr, wd in trainer_mod.TUNING_GRID:
                for seed in SEEDS:
                    is_qpaf = gate.startswith("qpaf")
                    is_canon = (lr, wd) == (0.01, 0.0)
                    val_score = 0.86 if (is_canon and is_qpaf) else 0.85
                    if gate == "qarf_v1" and (lr, wd) == (0.02, 0.0):
                        val_score = 0.865
                    run_row = {
                        "gate": gate,
                        "formulation": "v1" if gate.endswith("_v1") else "sa",
                        "granularity": "page" if is_qpaf else "query",
                        "lr": lr,
                        "weight_decay": wd,
                        "seed": seed,
                        "val_clean_ndcg10": val_score,
                        "state_dict_sha256": f"sha_{gate}_{lr}_{wd}_{seed}",
                    }
                    if gate.endswith("_v1"):
                        run_row["best_epoch"] = 19 if is_qpaf else 7
                    else:
                        run_row["epochs"] = 40
                        run_row["average_from"] = 20
                    synthetic_runs.append(run_row)

        grid_summary = trainer_mod.build_training_grid_summary(
            trained_static={"anchor": [0.0, 0.1, 0.9], "train_ndcg10": 0.84},
            run_records=synthetic_runs,
            raw_scores_sha256=trainer_mod.EXPECTED_RAW_SCORES_SHA256,
            qrels_train_sha256="tr_sha",
            qrels_val_sha256="val_sha",
        )
        _assert_no_forbidden_keys(grid_summary)
        self.assertFalse(grid_summary["qrels_confirmation_read"])
        self.assertFalse(grid_summary["qrels_test_read"])
        shared = grid_summary["tracks"]["shared_recipe"]
        tuned = grid_summary["tracks"]["tuned"]
        self.assertEqual(tuned["qarf_v1"]["lr"], 0.02)
        self.assertEqual(shared["qarf_v1"]["lr"], 0.01)
        self.assertEqual(shared["qarf_v1"]["per_seed"]["20260820"]["best_epoch"], 7)
        self.assertEqual(shared["qpaf_v1"]["per_seed"]["20260820"]["best_epoch"], 19)
        self.assertNotEqual(
            shared["qarf_v1"]["per_seed"]["20260820"]["best_epoch"],
            shared["qpaf_v1"]["per_seed"]["20260820"]["best_epoch"],
        )

        # Verify grid_summary plugs directly into multiseed_engine.lock_policy.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            grid_p = root / "training-grid-summary.json"
            audit_p = root / "audit.json"
            man_p = root / "manifest.json"
            s1_p = root / "stage1.json"
            pol_p = root / "frozen-policy.json"
            grid_p.write_text(json.dumps(grid_summary), encoding="utf-8")
            audit_p.write_text(json.dumps({"qrels_read": False}), encoding="utf-8")
            man_p.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "subsets": {"finance_en": {"locked_query_count": 2}},
                    }
                ),
                encoding="utf-8",
            )
            s1_p.write_text(
                json.dumps({"qrels_read": False, "subsets": {"finance_en": {"query_count": 2}}}),
                encoding="utf-8",
            )
            policy = lock_policy(grid_p, audit_p, man_p, s1_p, pol_p)
            self.assertEqual(
                policy["locked_tracks"]["shared_recipe"]["qarf_v1"]["per_seed"]["20260820"]["best_epoch"],
                7,
            )
            self.assertEqual(
                policy["locked_tracks"]["shared_recipe"]["qpaf_v1"]["per_seed"]["20260820"]["best_epoch"],
                19,
            )

    def test_v2_ocr_preserves_empty_pages_for_visual_channel(self) -> None:
        ocr_mod = _import_worker_with_stub("modal_v2_ocr", is_local=False)

        blank_empty = ocr_mod.normalize_ocr_result("", timed_out=False)
        self.assertEqual(
            blank_empty,
            {"text": "", "status": "NO_TEXT_DETECTED", "preserve_page": True, "error": None},
        )
        blank_ws = ocr_mod.normalize_ocr_result("  \n\t  ")
        self.assertEqual(
            blank_ws,
            {"text": "", "status": "NO_TEXT_DETECTED", "preserve_page": True, "error": None},
        )
        blank_none = ocr_mod.normalize_ocr_result(None)
        self.assertEqual(
            blank_none,
            {"text": "", "status": "NO_TEXT_DETECTED", "preserve_page": True, "error": None},
        )

        ok_res = ocr_mod.normalize_ocr_result("  Figure 1: Revenue Mix\n ")
        self.assertEqual(
            ok_res,
            {"text": "Figure 1: Revenue Mix", "status": "OK", "preserve_page": True, "error": None},
        )

        to_res = ocr_mod.normalize_ocr_result("partial", timed_out=True, error="timeout")
        self.assertEqual(
            to_res,
            {"text": "", "status": "OCR_TIMEOUT", "preserve_page": True, "error": "timeout"},
        )

        err_res = ocr_mod.normalize_ocr_result("bad", timed_out=False, error="tesseract exit 1")
        self.assertEqual(
            err_res,
            {"text": "", "status": "OCR_ERROR", "preserve_page": True, "error": "tesseract exit 1"},
        )

        # Verify corpus payload assembly preserves NO_TEXT_DETECTED pages as "" while excluding excluded docs.
        payload, overview = ocr_mod.assemble_ocr_payload(
            slug="biomedical",
            domain="vidore/biomedical_lectures_eng_v2",
            revision="e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
            excluded_doc_ids=["dup_doc"],
            page_records=[
                {"corpus_id": "p_blank", "doc_id": "keep_doc", "result": blank_empty},
                {"corpus_id": "p_text", "doc_id": "keep_doc", "result": ok_res},
            ],
            raw_page_count=3,
            excluded_page_count=1,
            tesseract_version="tesseract 5.3.0",
            elapsed_seconds=1.25,
        )
        self.assertEqual(payload["page_ids"], ["p_blank", "p_text"])
        self.assertEqual(payload["texts"]["p_blank"], "")
        self.assertEqual(payload["texts"]["p_text"], "Figure 1: Revenue Mix")
        self.assertEqual(payload["statuses"]["p_blank"], "NO_TEXT_DETECTED")
        self.assertEqual(overview["page_count"], 2)
        self.assertEqual(overview["preserved_pages"], 2)
        self.assertEqual(overview["status_counts"]["NO_TEXT_DETECTED"], 1)
        self.assertEqual(overview["status_counts"]["OK"], 1)
        self.assertNotIn("texts", overview)
        _assert_no_forbidden_keys(payload)
        _assert_no_forbidden_keys(overview)

    def test_trainer_rejects_test_diagnostic_and_confirmation_ids_in_qrels(self) -> None:
        trainer_mod = _import_worker_with_stub("modal_train_eval_cpu", is_local=False)

        qrels_train = {"train_q1": {"p1": 1}, "train_q2": {"p2": 1}}
        qrels_val = {"val_q1": {"p3": 1}}
        forbidden = trainer_mod.build_forbidden_id_set(
            test_clean_ids=["test_clean_1"],
            phase1_query_ids=["p1_hr_0", "p1_ind_5"],
            confirmation_query_ids=["finance_en_q1", "biomedical_q2"],
        )
        trainer_mod.assert_no_test_label_leak(qrels_train, qrels_val, forbidden)

        for leaked_id in ("test_clean_1", "p1_hr_0", "finance_en_q1", "biomedical_q2"):
            with self.assertRaises(ValueError):
                trainer_mod.assert_no_test_label_leak(
                    {**qrels_train, leaked_id: {"p9": 1}},
                    qrels_val,
                    forbidden,
                )
            with self.assertRaises(ValueError):
                trainer_mod.assert_no_test_label_leak(
                    qrels_train,
                    {**qrels_val, leaked_id: {"p9": 1}},
                    forbidden,
                )

    def test_stage1_rejects_forbidden_query_fields_and_enforces_2p50_budget_cap(self) -> None:
        stage1_mod = _import_worker_with_stub("modal_stage1_extract", is_local=False)

        self.assertAlmostEqual(stage1_mod.HARD_CAP_USD, 2.50, places=12)
        self.assertAlmostEqual(stage1_mod.RATE_USD_PER_S, 0.000206, places=12)
        self.assertEqual(stage1_mod.CHANNEL_DEPTH, 200)

        valid_rows = [
            {
                "query_id": "q2",
                "query": "Second clean question?",
                "language": "english",
                "namespaced_query_id": "finance_en::q2",
            },
            {"query_id": "q1", "query": "First clean question?", "language": "english"},
        ]
        self.assertEqual(
            stage1_mod.validate_query_rows(valid_rows),
            [("q1", "First clean question?"), ("q2", "Second clean question?")],
        )

        for bad_row in (
            {"query_id": "q1", "query": "Valid?", "language": "english", "gpt-4o-reasoning": "leak"},
            {"query_id": "q1", "query": "Valid?", "language": "english", "raw_answers": ["$10"]},
            {"query_id": "q1", "query": "Valid?", "language": "english", "answer": "$10"},
            {"query_id": "q1", "query": "Valid?", "language": "english", "summary": "leak"},
            {"query_id": "q1", "query": "Valid?", "language": "english", "unknown_extra": 1},
            {"query_id": "q1", "query": "Valid?", "language": "french"},
            {"query_id": "", "query": "Valid?", "language": "english"},
            {"query_id": "q1", "query": "   ", "language": "english"},
        ):
            with self.assertRaises(ValueError):
                stage1_mod.validate_query_rows([bad_row])

        with self.assertRaises(ValueError):
            stage1_mod.validate_query_rows(
                [
                    {"query_id": "dup", "query": "Q1", "language": "english"},
                    {"query_id": "dup", "query": "Q2", "language": "english"},
                ]
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            import pyarrow as pa
            import pyarrow.parquet as pq

            tmp = Path(tmpdir)
            # Verify _load_corpus_metadata on real V2 & V3 Parquet shards and ordered_positions/BM25Index.
            v2_pq = tmp / "v2_corpus.parquet"
            pq.write_table(
                pa.table(
                    {
                        "corpus-id": ["p_b", "p_excl", "p_a"],
                        "doc-id": ["doc1", "doc_dup", "doc2"],
                        "summary": ["must_not_be_read", "dup_sum", "must_not_be_read_2"],
                    }
                ),
                v2_pq,
            )
            v2_pids, v2_p2d, v2_md = stage1_mod._load_corpus_metadata(
                [v2_pq], need_markdown=False, excluded_doc_ids=["doc_dup"]
            )
            self.assertEqual(v2_pids, ["p_a", "p_b"])
            self.assertEqual(v2_p2d, {"p_a": "doc2", "p_b": "doc1"})
            self.assertIsNone(v2_md)

            v3_pq = tmp / "v3_corpus.parquet"
            pq.write_table(
                pa.table(
                    {
                        "corpus_id": ["p_2", "p_1"],
                        "doc_id": ["d2", "d1"],
                        "markdown": ["balance sheet 2024", ""],
                    }
                ),
                v3_pq,
            )
            v3_pids, _, v3_md = stage1_mod._load_corpus_metadata(
                [v3_pq], need_markdown=True, excluded_doc_ids=[]
            )
            self.assertEqual(v3_pids, ["p_1", "p_2"])
            self.assertEqual(v3_md, ["", "balance sheet 2024"])
            self.assertEqual(stage1_mod.ordered_positions(["p_b", "p_a"], [0.5, 0.5]), [1, 0])
            bm25 = stage1_mod.BM25Index(["", "balance sheet 2024"])
            bm25_scores = bm25.search("balance")
            self.assertEqual(float(bm25_scores[0]), 0.0)
            self.assertGreater(float(bm25_scores[1]), 0.0)

            ledger_path = tmp / "budget-ledger.json"
            s1_gpu = 2.00 / stage1_mod.RATE_USD_PER_S
            updated = stage1_mod.check_and_record_budget(
                ledger_path,
                "stage1:economics",
                s1_gpu,
                metadata={"slug": "economics"},
            )
            self.assertAlmostEqual(updated["cap_usd"], 2.50, places=12)
            self.assertAlmostEqual(updated["total_usd"], 2.00, places=12)
            self.assertAlmostEqual(updated["remaining_usd"], 0.50, places=12)
            _assert_no_forbidden_keys(updated)

            # Dry check within cap succeeds without writing.
            preflight_ok = stage1_mod.check_and_record_budget(
                ledger_path,
                "preflight:biomedical",
                0.0,
                estimated_next_usd=0.45,
                dry_check_only=True,
            )
            self.assertTrue(preflight_ok["allowed"])
            self.assertEqual(len(json.loads(ledger_path.read_text(encoding="utf-8"))["entries"]), 1)

            # Projected overrun must raise RuntimeError and leave ledger unchanged.
            with self.assertRaises(RuntimeError):
                stage1_mod.check_and_record_budget(
                    ledger_path,
                    "preflight:finance_en",
                    0.0,
                    estimated_next_usd=0.51,
                    dry_check_only=True,
                )
            with self.assertRaises(RuntimeError):
                stage1_mod.check_and_record_budget(
                    ledger_path,
                    "stage1:finance_en",
                    0.51 / stage1_mod.RATE_USD_PER_S,
                )
            self.assertAlmostEqual(
                json.loads(ledger_path.read_text(encoding="utf-8"))["total_usd"],
                2.00,
                places=12,
            )

    def test_modal_workers_isolated_root_import_and_budget_guard(self) -> None:
        import ast
        import importlib.util
        import shutil
        from unittest.mock import patch

        worker_names = (
            "modal_v2_ocr",
            "modal_stage1_extract",
            "modal_train_eval_cpu",
        )
        heavy_top_level = {
            "torch",
            "numpy",
            "pyarrow",
            "pandas",
            "PIL",
            "requests",
            "sentence_transformers",
            "colpali_engine",
            "huggingface_hub",
            "peft",
            "qpaf",
            "audit_confirmation",
            "multiseed_math",
            "multiseed_engine",
            "budget_guard",
            "ablation_math",
        }

        # Verify zero heavy/repo-local top-level imports in all 3 worker files.
        for name in worker_names:
            src = EVIDENCE_DIR / f"{name}.py"
            tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".", 1)[0]
                        self.assertNotIn(
                            top_pkg,
                            heavy_top_level,
                            msg=f"{name}.py must not import {top_pkg!r} at top-level",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".", 1)[0]
                    self.assertNotIn(
                        top_pkg,
                        heavy_top_level,
                        msg=f"{name}.py must not import from {top_pkg!r} at top-level",
                    )

        # Copy each worker standalone into an isolated temp dir mimicking /root/.
        with tempfile.TemporaryDirectory() as tmpdir:
            isolated_dir = Path(tmpdir)
            for name in worker_names:
                shutil.copy2(EVIDENCE_DIR / f"{name}.py", isolated_dir / f"{name}.py")

            stub = _make_modal_stub(is_local=False)
            cleaned_path = [
                p for p in sys.path if Path(p or ".").resolve() != EVIDENCE_DIR.resolve()
            ]
            for name in worker_names:
                dst = isolated_dir / f"{name}.py"
                spec = importlib.util.spec_from_file_location(f"_isolated_root_{name}", dst)
                self.assertIsNotNone(spec)
                module = importlib.util.module_from_spec(spec)
                with (
                    patch.dict(sys.modules, {"modal": stub}),
                    patch.object(sys, "path", [str(isolated_dir), *cleaned_path]),
                ):
                    spec.loader.exec_module(module)
                self.assertTrue(hasattr(module, "app"))
                self.assertGreaterEqual(len(module.app.functions), 1)
                for fn_cfg in module.app.functions.values():
                    self.assertEqual(fn_cfg.get("timeout"), 1800)
                    self.assertEqual(fn_cfg.get("retries"), 0)
                    self.assertIn("/jev", fn_cfg.get("volumes", {}))
                    if "gpu" in fn_cfg:
                        self.assertEqual(fn_cfg.get("gpu"), "L4")
                        self.assertEqual(fn_cfg.get("max_containers"), 4)

        # Verify local entrypoints enforce budget guard, SHA-256/leak refusal, and journal writes.
        ocr_mod = _import_worker_with_stub("modal_v2_ocr", is_local=False)
        stage1_mod = _import_worker_with_stub("modal_stage1_extract", is_local=False)
        trainer_mod = _import_worker_with_stub("modal_train_eval_cpu", is_local=False)

        class _DummyCall:
            def __init__(self, obj_id: str, payload: bytes):
                self.object_id = obj_id
                self._payload = payload

            def get(self, timeout: int = 1800) -> bytes:
                return self._payload

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ledger_path = root / "budget-ledger.json"
            manifest_path = root / "confirmation-queries-manifest.json"
            audit_path = root / "confirmation-overlap-audit.json"

            audit_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "qrels_read": False,
                        "confirmation_specs": {
                            "biomedical": {
                                "repo_id": "vidore/biomedical_lectures_eng_v2",
                                "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
                                "version": "v2",
                            }
                        },
                        "excluded_doc_ids": {"biomedical": ["dup_doc"]},
                    }
                ),
                encoding="utf-8",
            )
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "qrels_read": False,
                        "subsets": {
                            "biomedical": {
                                "repo_id": "vidore/biomedical_lectures_eng_v2",
                                "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
                                "version": "v2",
                                "locked_query_count": 2,
                                "locked_page_count": 4,
                                "excluded_doc_ids": ["dup_doc"],
                                "queries": [
                                    {
                                        "query_id": "bio_1",
                                        "namespaced_query_id": "biomedical::bio_1",
                                        "query": "What activates hexokinase?",
                                        "language": "english",
                                    },
                                    {
                                        "query_id": "bio_2",
                                        "namespaced_query_id": "biomedical::bio_2",
                                        "query": "Which step consumes ATP?",
                                        "language": "english",
                                    },
                                ],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Budget overrun in modal_stage1_extract.main raises RuntimeError before spawn.
            stage1_summary_path = root / "stage1-biomedical.json"
            stage1_p2d_path = root / "biomedical_p2d.json"
            stage1_calls_path = root / "stage1.calls.json"
            with self.assertRaises(RuntimeError):
                stage1_mod.main(
                    slug="biomedical",
                    manifest_json=str(manifest_path),
                    audit_json=str(audit_path),
                    out_summary=str(stage1_summary_path),
                    out_p2d=str(stage1_p2d_path),
                    ledger=str(ledger_path),
                    calls_log=str(stage1_calls_path),
                    visual_shards=2,
                    projected_usd=2.60,
                )

            # Successful Stage-1 entrypoint call with visual_shards=2 writes ledger, p2d, calls, overview.
            def _fake_vis_spawn(slug, domain, revision, excluded_doc_ids, shard_idx, num_shards):
                return _DummyCall(
                    f"fc-vis-{shard_idx}",
                    json.dumps({"shard_index": shard_idx, "gpu_seconds": 50.0 + shard_idx}).encode("utf-8"),
                )

            def _fake_s1_spawn(slug, domain, revision, version, query_rows, excluded_doc_ids, visual_shards):
                return _DummyCall(
                    "fc-s1",
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "qrels_read": False,
                            "manifest": {
                                "slug": slug,
                                "domain": domain,
                                "revision": revision,
                                "version": version,
                                "page_count": 4,
                                "doc_count": 2,
                                "query_count": 2,
                                "channel_depth": 200,
                                "visual_shards": visual_shards,
                                "stage1_cache_path": f"/jev/qpaf-qarf-multiseed-20261209/{slug}/stage1_cache.json.gz",
                                "stage1_sha256": "abc123",
                                "gpu_seconds": 40.0,
                            },
                            "page_to_doc": {"p1": "d1", "p2": "d1", "p3": "d2", "p4": "d2"},
                            "excluded_doc_ids": excluded_doc_ids,
                            "gpu_seconds": 40.0,
                        }
                    ).encode("utf-8"),
                )

            with (
                patch.object(stage1_mod.encode_visual_shard, "spawn", side_effect=_fake_vis_spawn, create=True),
                patch.object(stage1_mod.extract_stage1_subset, "spawn", side_effect=_fake_s1_spawn, create=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                stage1_mod.main(
                    slug="biomedical",
                    manifest_json=str(manifest_path),
                    audit_json=str(audit_path),
                    out_summary=str(stage1_summary_path),
                    out_p2d=str(stage1_p2d_path),
                    ledger=str(ledger_path),
                    calls_log=str(stage1_calls_path),
                    visual_shards=2,
                    projected_usd=0.45,
                )

            self.assertTrue(stage1_summary_path.is_file())
            self.assertTrue(stage1_p2d_path.is_file())
            self.assertTrue(stage1_calls_path.is_file())
            s1_out = json.loads(stage1_summary_path.read_text(encoding="utf-8"))
            _assert_no_forbidden_keys(s1_out)
            ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(ledger_data["total_gpu_seconds"], 141.0, places=12)
            _assert_no_forbidden_keys(ledger_data)

            # Successful OCR entrypoint call writes overview without forbidden keys.
            ocr_out = root / "ocr-biomedical.json"
            ocr_calls = root / "ocr.calls.json"
            with (
                patch.object(
                    ocr_mod.ocr_v2_subset,
                    "spawn",
                    return_value=_DummyCall(
                        "fc-ocr-1",
                        json.dumps(
                            {
                                "schema_version": "1.0",
                                "qrels_read": False,
                                "slug": "biomedical",
                                "domain": "vidore/biomedical_lectures_eng_v2",
                                "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
                                "page_count": 4,
                                "doc_count": 2,
                                "preserved_pages": 4,
                                "status_counts": {"OK": 3, "NO_TEXT_DETECTED": 1, "OCR_TIMEOUT": 0, "OCR_ERROR": 0},
                                "tesseract_version": "tesseract 5.3.0",
                                "ocr_sha256": "deadbeef",
                                "elapsed_seconds": 3.5,
                            }
                        ).encode("utf-8"),
                    ),
                    create=True,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ocr_mod.main(
                    slug="biomedical",
                    audit_json=str(audit_path),
                    out_summary=str(ocr_out),
                    calls_log=str(ocr_calls),
                )
            self.assertTrue(ocr_out.is_file())
            self.assertTrue(ocr_calls.is_file())
            _assert_no_forbidden_keys(json.loads(ocr_out.read_text(encoding="utf-8")))

            # Trainer entrypoint refuses wrong raw_scores SHA-256 before spawning.
            bad_raw = root / "raw_scores.parquet"
            bad_raw.write_bytes(b"not-valid-parquet")
            splits_p = root / "splits_clean.json"
            splits_p.write_text(
                json.dumps({"splits": {"train_clean": ["tr1"], "val_clean": ["v1"], "test_clean": ["te1"]}}),
                encoding="utf-8",
            )
            qtr_p = root / "qrels_train.json"
            qtr_p.write_text('{"tr1": {"p1": 1}}', encoding="utf-8")
            qval_p = root / "qrels_val.json"
            qval_p.write_text('{"v1": {"p2": 1}}', encoding="utf-8")
            vs_p = root / "vidoseek.json"
            vs_p.write_text('{"examples": [{"uid": "tr1", "query": "Q"}]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                trainer_mod.main(
                    raw_scores=str(bad_raw),
                    splits_clean=str(splits_p),
                    qrels_train=str(qtr_p),
                    qrels_val=str(qval_p),
                    queries_json=str(vs_p),
                    manifest_json=str(manifest_path),
                    out_grid_summary=str(root / "training-grid-summary.json"),
                    out_cache_dir=str(root / "cache"),
                    calls_log=str(root / "train.calls.json"),
                )

            # With valid raw_scores SHA-256, main() enforces label leak check and splits bundle outputs.
            import gzip as _gzip

            tiny_raw_sha = hashlib.sha256(bad_raw.read_bytes()).hexdigest()
            qtr_leak = root / "qrels_train_leak.json"
            qtr_leak.write_text('{"tr1": {"p1": 1}, "bio_1": {"p2": 1}}', encoding="utf-8")
            with (
                patch.object(trainer_mod, "EXPECTED_RAW_SCORES_SHA256", tiny_raw_sha),
                self.assertRaises(ValueError),
            ):
                trainer_mod.main(
                    raw_scores=str(bad_raw),
                    splits_clean=str(splits_p),
                    qrels_train=str(qtr_leak),
                    qrels_val=str(qval_p),
                    queries_json=str(vs_p),
                    manifest_json=str(manifest_path),
                    out_grid_summary=str(root / "training-grid-summary.json"),
                    out_cache_dir=str(root / "cache"),
                    calls_log=str(root / "train.calls.json"),
                )

            # Full mocked bundle (via chunked Volume transfer) writes grid summary & engine-ready caches.
            syn_runs = []
            for gate in trainer_mod.GATE_NAMES:
                for lr, wd in trainer_mod.TUNING_GRID:
                    for seed in SEEDS:
                        r = {
                            "gate": gate,
                            "formulation": "v1" if gate.endswith("_v1") else "sa",
                            "granularity": "page" if gate.startswith("qpaf") else "query",
                            "lr": lr,
                            "weight_decay": wd,
                            "seed": seed,
                            "val_clean_ndcg10": 0.86 if (lr, wd) == (0.01, 0.0) else 0.85,
                            "state_dict_sha256": f"sd_{gate}_{lr}_{wd}_{seed}",
                        }
                        if gate.endswith("_v1"):
                            r["best_epoch"] = 12
                        syn_runs.append(r)

            syn_grid = trainer_mod.build_training_grid_summary(
                trained_static={"anchor": [0.0, 0.1, 0.9], "train_ndcg10": 0.84},
                run_records=syn_runs,
                raw_scores_sha256=tiny_raw_sha,
                qrels_train_sha256="tr",
                qrels_val_sha256="val",
            )
            bio_scores = {
                m: {
                    str(s): {
                        "bio_1": {"p1": 0.9, "p2": 0.1},
                        "bio_2": {"p3": 0.8, "p4": 0.2},
                    }
                    for s in SEEDS
                }
                for m in MODEL_NAMES
            }
            vs_scores = {
                m: {str(s): {"te1": {"doc1_page_0001": 0.9, "doc1_page_0002": 0.2}} for s in SEEDS}
                for m in MODEL_NAMES
            }
            full_bundle = {
                "schema_version": "1.0",
                "qrels_confirmation_read": False,
                "qrels_test_read": False,
                "grid_summary": syn_grid,
                "state_dicts": {"tuned": {}, "shared_recipe": {}},
                "page_to_doc": {
                    "vidoseek_test_clean": {"doc1_page_0001": "doc1", "doc1_page_0002": "doc1"},
                    "phase1_vidore": {"hr": {"p_hr": "d_hr"}},
                    "confirmation": {"biomedical": {"p1": "d1", "p2": "d1", "p3": "d2", "p4": "d2"}},
                },
                "predictions": {
                    "vidoseek_test_clean": {
                        "tuned": {"vidoseek_test_clean": vs_scores},
                        "shared_recipe": {"vidoseek_test_clean": vs_scores},
                    },
                    "phase1_vidore": {
                        "tuned": {
                            "hr": {
                                m: {str(s): {"hr_q1": {"p_hr": 0.8}} for s in SEEDS}
                                for m in MODEL_NAMES
                            }
                        },
                        "shared_recipe": {
                            "hr": {
                                m: {str(s): {"hr_q1": {"p_hr": 0.8}} for s in SEEDS}
                                for m in MODEL_NAMES
                            }
                        },
                    },
                    "confirmation": {
                        "tuned": {"biomedical": bio_scores},
                        "shared_recipe": {"biomedical": bio_scores},
                    },
                },
            }
            bundle_gz_bytes = _gzip.compress(json.dumps(full_bundle).encode("utf-8"), mtime=0)
            pointer_gz = _gzip.compress(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "bundle_on_volume": True,
                        "volume_path": "/jev/qpaf-qarf-multiseed-20261209/train_eval_bundle.json.gz",
                        "size_bytes": len(bundle_gz_bytes),
                        "sha256": hashlib.sha256(bundle_gz_bytes).hexdigest(),
                    }
                ).encode("utf-8"),
                mtime=0,
            )

            out_grid_p = root / "training-grid-summary.json"
            out_cache_p = root / "cache_out"
            train_calls_p = root / "train.calls.json"
            with (
                patch.object(trainer_mod, "EXPECTED_RAW_SCORES_SHA256", tiny_raw_sha),
                patch.object(
                    trainer_mod.train_and_score_all,
                    "spawn",
                    return_value=_DummyCall("fc-train-1", pointer_gz),
                    create=True,
                ),
                patch.object(
                    trainer_mod.fetch_bundle_chunk,
                    "spawn",
                    side_effect=lambda off, sz: _DummyCall(
                        f"fc-chunk-{off}", bundle_gz_bytes[off : off + sz]
                    ),
                    create=True,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                trainer_mod.main(
                    raw_scores=str(bad_raw),
                    splits_clean=str(splits_p),
                    qrels_train=str(qtr_p),
                    qrels_val=str(qval_p),
                    queries_json=str(vs_p),
                    manifest_json=str(manifest_path),
                    out_grid_summary=str(out_grid_p),
                    out_cache_dir=str(out_cache_p),
                    calls_log=str(train_calls_p),
                )

            self.assertTrue(out_grid_p.is_file())
            self.assertTrue(train_calls_p.is_file())
            self.assertTrue((out_cache_p / "confirmation" / "predictions_raw.json").is_file())
            self.assertTrue((out_cache_p / "confirmation" / "biomedical" / "page_to_doc.json").is_file())
            self.assertTrue((out_cache_p / "diagnostic" / "vidoseek_test_clean_predictions.json").is_file())
            self.assertTrue((out_cache_p / "diagnostic" / "phase1_vidore_predictions.json").is_file())

            # Plug directly into multiseed_engine.lock_policy, seal_predictions, and evaluate_diagnostic!
            s1_sum_p = root / "stage1-summary.json"
            s1_sum_p.write_text(
                json.dumps({"qrels_read": False, "subsets": {"biomedical": {"query_count": 2}}}),
                encoding="utf-8",
            )
            pol_p = root / "frozen-policy.json"
            lock_policy(out_grid_p, audit_path, manifest_path, s1_sum_p, pol_p)
            seal = seal_predictions(
                out_cache_p / "confirmation" / "predictions_raw.json",
                pol_p,
                manifest_path,
                out_cache_p / "confirmation" / "predictions_sealed.json",
                root / "confirmation.seal.json",
            )
            self.assertFalse(seal["qrels_read"])
            diag = evaluate_diagnostic(
                json.loads((out_cache_p / "diagnostic" / "vidoseek_test_clean_predictions.json").read_text(encoding="utf-8")),
                {"vidoseek_test_clean": {"te1": {"doc1_page_0001": 1.0}}},
                {
                    "vidoseek_test_clean": json.loads(
                        (out_cache_p / "diagnostic" / "vidoseek_test_clean_page_to_doc.json").read_text(encoding="utf-8")
                    )
                },
                graded=False,
                dataset_name="vidoseek_test_clean",
                draws=50,
            )
            self.assertEqual(diag["total_queries"], 1)


class TestVerifyBundleHelpers(unittest.TestCase):
    """Task 7: Fresh-clone portability, hygiene scanners, and seal/hash checks for verify_bundle."""

    def test_unittest_ok_regex_accepts_skipped_and_rejects_failed(self) -> None:
        from verify_bundle import UNITTEST_OK_RE

        self.assertIsNotNone(UNITTEST_OK_RE.search("Ran 20 tests in 1.23s\n\nOK\n"))
        self.assertIsNotNone(
            UNITTEST_OK_RE.search("Ran 20 tests in 1.23s\n\nOK (skipped=1)\n")
        )
        self.assertIsNone(
            UNITTEST_OK_RE.search("Ran 20 tests in 1.23s\n\nFAILED (failures=1)\n")
        )
        self.assertIsNone(
            UNITTEST_OK_RE.search("Ran 20 tests in 1.23s\n\nFAILED (errors=1)\n")
        )

    def test_forbidden_fields_finite_and_hardcoded_user_path_scanners(self) -> None:
        from verify_bundle import (
            _assert_all_finite,
            _find_forbidden_keys,
            _find_hardcoded_user_paths,
        )

        self.assertEqual(_find_forbidden_keys({"a": [{"b": 1}]}), [])
        hits = _find_forbidden_keys(
            {"nested": [{"gpt-4o-reasoning": "leak"}, {"bounding_boxes": []}]}
        )
        self.assertEqual(len(hits), 2)

        self.assertEqual(_assert_all_finite({"ok": [1.0, -2.5]}), [])
        self.assertEqual(len(_assert_all_finite({"bad": float("nan")})), 1)
        self.assertEqual(len(_assert_all_finite({"bad": float("inf")})), 1)

        self.assertEqual(
            _find_hardcoded_user_paths('$repoRoot = (git rev-parse --show-toplevel).Trim()\n$dataRoot = $repoRoot\n'),
            [],
        )
        self.assertGreaterEqual(
            len(_find_hardcoded_user_paths("bad path C:/Users/lanph/repo and C:\\Users\\bob\\x")),
            2,
        )

    def test_resolve_verification_out_path_and_cache_portability(self) -> None:
        from unittest.mock import patch
        from verify_bundle import check_seals_and_opening, resolve_verification_out_path

        ev_dir = Path("/tmp/fake_ev")
        self.assertEqual(
            resolve_verification_out_path(ev_dir, check_hashes=False, out_path=None),
            ev_dir / "verification.json",
        )
        self.assertIsNone(
            resolve_verification_out_path(ev_dir, check_hashes=True, out_path=None)
        )
        custom_out = Path("/tmp/custom.json")
        self.assertEqual(
            resolve_verification_out_path(ev_dir, check_hashes=True, out_path=custom_out),
            custom_out,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wk = tmp / "repo"
            ev = wk / "ev"
            ev.mkdir(parents=True)

            audit_p = ev / "confirmation-overlap-audit.json"
            man_p = ev / "confirmation-queries-manifest.json"
            s1_p = ev / "stage1-summary.json"
            tg_p = ev / "training-grid-summary.json"
            for p, payload in (
                (audit_p, {"qrels_read": False}),
                (man_p, {"qrels_read": False}),
                (s1_p, {"qrels_read": False}),
                (tg_p, {"qrels_confirmation_read": False, "qrels_test_read": False}),
            ):
                p.write_text(json.dumps(payload), encoding="utf-8")

            policy_p = ev / "frozen-policy.json"
            policy_p.write_text(
                json.dumps(
                    {
                        "qrels_confirmation_read": False,
                        "qrels_test_read": False,
                        "inputs_sha256": {
                            "audit": hashlib.sha256(audit_p.read_bytes()).hexdigest(),
                            "manifest": hashlib.sha256(man_p.read_bytes()).hexdigest(),
                            "stage1_summary": hashlib.sha256(s1_p.read_bytes()).hexdigest(),
                            "training_summary": hashlib.sha256(tg_p.read_bytes()).hexdigest(),
                        },
                    }
                ),
                encoding="utf-8",
            )
            policy_sha = hashlib.sha256(policy_p.read_bytes()).hexdigest()
            manifest_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

            pred_bytes = b'{"tracks": {}}\n'
            pred_sha = hashlib.sha256(pred_bytes).hexdigest()
            seal = {
                "qrels_read": False,
                "policy_sha256": policy_sha,
                "manifest_sha256": manifest_sha,
                "predictions_sha256": pred_sha,
                "predictions_size_bytes": len(pred_bytes),
                "sealed_utc": "2026-12-09T16:46:19.734422+00:00",
                "total_locked_queries": 584,
            }
            (ev / "confirmation-predictions.seal.json").write_text(
                json.dumps(seal), encoding="utf-8"
            )
            (ev / "confirmation-results.json").write_text(
                json.dumps(
                    {
                        "policy_sha256": policy_sha,
                        "predictions_sha256": pred_sha,
                        "qrels_sha256": "a" * 64,
                        "seal": seal,
                        "sealed_utc": seal["sealed_utc"],
                        "opened_utc": "2026-12-09T16:47:57.178625+00:00",
                    }
                ),
                encoding="utf-8",
            )

            # Without local cache: passes when require_local_cache=False, fails when True.
            with patch("verify_bundle.find_ancestor_path", return_value=None):
                res_no_cache = check_seals_and_opening(wk, ev, require_local_cache=False)
                self.assertTrue(res_no_cache["passed"])
                res_req_cache = check_seals_and_opening(wk, ev, require_local_cache=True)
                self.assertFalse(res_req_cache["passed"])

            # With tampered local cache: fails even when require_local_cache=False.
            bad_cache = tmp / "predictions_sealed.json"
            bad_cache.write_bytes(b"tampered!")
            with patch("verify_bundle.find_ancestor_path", return_value=bad_cache):
                res_tampered = check_seals_and_opening(wk, ev, require_local_cache=False)
                self.assertFalse(res_tampered["passed"])

            # With valid local cache: passes under require_local_cache=True.
            bad_cache.write_bytes(pred_bytes)
            with patch("verify_bundle.find_ancestor_path", return_value=bad_cache):
                res_ok = check_seals_and_opening(wk, ev, require_local_cache=True)
                self.assertTrue(res_ok["passed"])


if __name__ == "__main__":
    unittest.main()
